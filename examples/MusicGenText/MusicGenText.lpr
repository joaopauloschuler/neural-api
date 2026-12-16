program MusicGenText;
(*
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

Coded by Claude (AI).
*)

// MusicGenText -- the END-TO-END TEXT-CONDITIONED MusicGen demo. A free-text
// prompt is tokenized, run through the REAL T5 text ENCODER, and used to
// condition the MusicGen DECODER, whose EnCodec code stack is synthesized to a
// waveform by the EnCodec decoder:
//
//   prompt text
//     -> T5 SentencePiece tokenizer (real model) OR fixed ids (pico demo)
//     -> T5 text ENCODER (BuildT5FromSafeTensors)
//     -> the encoder's final hidden states (EncSeq x text_d_model)
//     -> MusicGen enc_to_dec_proj -> cross-attention conditioning
//     -> MusicGen DECODER greedy/sampled delay-pattern decode -> [K][frames]
//     -> EnCodec audio DECODER (BuildEnCodecFromSafeTensors) -> mono waveform
//     -> SaveVolumeToWav16 -> a .wav clip
//
// TWO MODES
// ---------
// 1. REAL CHECKPOINT (--download): fetches three STANDARD public HF repos
//    through the native Pascal Hub helper (neuralhfhub, no Python) and imports
//    each directly from its own snapshot -- NO splitting/conversion step:
//        facebook/musicgen-small  -> the LM decoder (the importer reads only
//                                    the decoder.* / enc_to_dec_proj.* keys and
//                                    ignores the bundled text/audio encoders)
//        google-t5/t5-base        -> the T5 text encoder + SentencePiece tokenizer
//        facebook/encodec_32khz   -> the 32 kHz audio codec
//    Downloads are cached under ~/.cache/neural-api/hub, so re-runs are offline.
//    The --prompt text is tokenized with the real T5 tokenizer, so the words
//    genuinely steer the music. This produces REAL audio.
//
// 2. PICO DEMO (no --download): the self-contained fallback on the committed
//    RANDOM fixtures (tests/fixtures/tiny_musicgen*, tiny_musicgen_t5enc*,
//    tiny_musicgen_encodec*) with a FIXED pseudo-prompt id sequence -- no
//    network, pure CPU, a fraction of a second. The weights are untrained
//    random, so the clip is NOISE; this only exercises the full wiring.
//
// Usage:
//   MusicGenText                                  # pico demo (random, noise)
//   MusicGenText --download --prompt "lo-fi hip hop beat to relax to"
//   MusicGenText --download --prompt "..." --seconds 8 --guidance 3.0
//   MusicGenText --download --prompt "..." --topk 250 --temperature 1.0
//   MusicGenText --download --prompt "..." --topk 0    # force greedy (drone!)
//   MusicGenText --frames 6 --no-cache            # explicit pico frame count
//   MusicGenText --print-model                    # print weights-per-layer tables
//   MusicGenText --download --prompt "..." --no-gpu      # force CPU
//   MusicGenText --download --prompt "..." --gpu-device 1 # pick OpenCL device
// Repo overrides: --musicgen-repo / --t5-repo / --encodec-repo. Gated repos:
// set HF_TOKEN in the environment.
//
// GPU OFFLOAD (OpenCL): when built with -dOpenCL (the default .lpi config) the
// T5 text encoder and the MusicGen decoder offload their conv/linear matmuls to
// the GPU by default; --no-gpu forces CPU and --gpu-platform N / --gpu-device N
// select the OpenCL device. The decode loop's hot path runs on the MusicGen
// width-1 step twins, which are offloaded too (TMusicGenModel.EnableOpenCL).
// The EnCodec codec is a hand-rolled conv path (not a TNNet) and stays on CPU.
//
// DECODE DEFAULTS (--download mode): MusicGen is trained for top-k SAMPLING, so
// --download defaults to MusicGen's top_k=250 / temperature 1.0 and classifier-
// free guidance 3.0 -- the recipe that actually produces music. Greedy argmax
// (--topk 0) collapses into a repetitive drone and is for diagnostics only.
// --topk / --temperature set the per-codebook weighted top-k draw over
// softmax(logits/temperature); --guidance sets the CFG scale (two passes per
// step, KV-cache off). The KV-CACHE incremental-decode fast path
// (TMusicGenModel.GenerateEx with UseCache) is used when guidance = 1.0: each
// step feeds only the newest delayed frame and the self-attention heads reuse
// their cached K/V (bit-identical to the un-cached loop).

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cmem, cthreads,{$ENDIF}
  SysUtils, Math, StrUtils,
  neuralvolume, neuralnetwork, neuralpretrained, neuralaudio, neuralhfhub,
  neuralmusicgensession;

const
  PicoFixtureDir = '../../tests/fixtures/';
  OutWavName = 'musicgen_text_demo.wav';
  DefaultPrompt = 'lo-fi hip hop beat to relax to';

var
  Session: TMusicGenSession;
  SessionOptions: TMusicGenSessionOptions;
  Request: TMusicGenRequest;
  Repos: TMusicGenRepos;
  RepoFiles: TMusicGenRepoFilesArray;
  SnapshotDirs: array of string;
  Fetcher: THubFetcher;
  GenDefaults: TGenerationDefaults;
  EncStates, Wave: TNNetVolume;
  Codes: TNNetIntArr2D;
  EncSeq, NumFrames, k_i, t, i, RepoPos, FilePos: integer;
  OptionalPath: string;
  cmin, cmax, distinct, modeCount, modeId, cid: integer;
  CodeHist: array of integer;   // per-codebook id frequency (collapse check)
  Ids: array of integer;
  RealMode, ShowSummary: boolean;
  TickStart: QWord;   // captured before each timed model load / pipeline step
  Gpu: boolean;                  // OpenCL offload requested (T5 enc + MusicGen dec)

  // Milliseconds elapsed since TickStart, formatted as a human-readable string
  // (e.g. "1234 ms" or "12.34 s"). GetTickCount64 is a monotonic ms clock.
  function Elapsed(const StartTick: QWord): string;
  var ms: QWord;
  begin
    ms := GetTickCount64 - StartTick;
    if ms >= 1000 then Result := FormatFloat('0.00', ms / 1000.0) + ' s'
    else Result := IntToStr(ms) + ' ms';
  end;

  // Returns the value following a "--name" flag, or Def if the flag is absent.
  function ParseStrArg(const Name, Def: string): string;
  var a: integer;
  begin
    Result := Def;
    for a := 1 to ParamCount - 1 do
      if ParamStr(a) = Name then Result := ParamStr(a + 1);
  end;

  // Returns the float following a "--name" flag, or Def if absent/unparsable.
  function ParseFloatArg(const Name: string; Def: TNeuralFloat): TNeuralFloat;
  var a: integer; v: TNeuralFloat;
  begin
    Result := Def;
    for a := 1 to ParamCount - 1 do
      if (ParamStr(a) = Name) and TryStrToFloat(ParamStr(a + 1), v) then Result := v;
  end;

  // Returns the integer following a "--name" flag, or Def if absent/unparsable.
  function ParseIntArg(const Name: string; Def: integer): integer;
  var a, v: integer;
  begin
    Result := Def;
    for a := 1 to ParamCount - 1 do
      if (ParamStr(a) = Name) and TryStrToInt(ParamStr(a + 1), v) then Result := v;
  end;

  // True if a bare "--name" flag is present anywhere on the command line.
  function HasFlag(const Name: string): boolean;
  var a: integer;
  begin
    Result := False;
    for a := 1 to ParamCount do if ParamStr(a) = Name then Result := True;
  end;

begin
  WriteLn('MusicGen TEXT-CONDITIONED generation - prompt -> T5 -> music -> WAV');
  WriteLn('==================================================================');
  // Build-flags banner. The EnCodec LSTM / matmul speed depends ENTIRELY on
  // whether an AVX define reached the compiler: AVX2/AVX/AVX512 (+CPU64) turn on
  // AVXANY, which selects the hand-written asm dot-product; without them the
  // SCALAR fallback is compiled and DotProduct runs no faster than a plain loop.
  // If none of these print, the build is scalar - rebuild with -dAVX2.
  Write('[build] flags:');
  {$IFDEF AVX2}    Write(' AVX2');    {$ENDIF}
  {$IFDEF AVX}     Write(' AVX');     {$ENDIF}
  {$IFDEF AVX512}  Write(' AVX512');  {$ENDIF}
  {$IFDEF CPU64}   Write(' CPU64');   {$ENDIF}
  {$IFDEF OpenCL}  Write(' OpenCL');  {$ENDIF}
  {$IFDEF Release} Write(' Release'); {$ENDIF}
  {$IFDEF Debug}   Write(' Debug');   {$ENDIF}
  WriteLn;

  // ---- Mode selection ------------------------------------------------------
  RealMode := HasFlag('--download');
  // Per-layer weight tables are verbose and bury the timing log; print them
  // only on request. --print-model is the documented flag; --summary is kept as
  // a backward-compatible alias.
  ShowSummary := HasFlag('--print-model') or HasFlag('--summary');
  // OpenCL offload: ON by default when built with -dOpenCL (--no-gpu forces
  // CPU); a non-OpenCL build ignores the --gpu* flags entirely.
  Gpu := {$IFDEF OpenCL}not HasFlag('--no-gpu'){$ELSE}false{$ENDIF};

  if RealMode then
  begin
    // Fetch the files TMusicGenSession reads from the three standard repos
    // (cached; re-runs are offline).
    WriteLn('Downloading checkpoints via HuggingFace Hub (cache: ',
      HubGetCacheDir, ')...');
    Repos := DefaultMusicGenRepos();
    Repos.MusicGen := ParseStrArg('--musicgen-repo', Repos.MusicGen);
    Repos.T5 := ParseStrArg('--t5-repo', Repos.T5);
    Repos.EnCodec := ParseStrArg('--encodec-repo', Repos.EnCodec);
    RepoFiles := MusicGenSessionFiles(Repos);
    SetLength(SnapshotDirs, Length(RepoFiles));
    Fetcher := THubFetcher.Create;
    try
      for RepoPos := 0 to High(RepoFiles) do
      begin
        TickStart := GetTickCount64;
        SnapshotDirs[RepoPos] := Fetcher.FetchFiles(RepoFiles[RepoPos].RepoId,
          RepoFiles[RepoPos].FileNames);
        for FilePos := 0 to High(RepoFiles[RepoPos].OptionalFileNames) do
          Fetcher.TryFetchFile(RepoFiles[RepoPos].RepoId,
            RepoFiles[RepoPos].OptionalFileNames[FilePos], OptionalPath);
        WriteLn('[time] fetch ', RepoFiles[RepoPos].RepoId, ': ',
          Elapsed(TickStart));
      end;
    finally
      Fetcher.Free;
    end;
    SessionOptions := MusicGenSessionOptionsFromDirs(SnapshotDirs[0],
      SnapshotDirs[1], SnapshotDirs[2]);
    if SessionOptions.T5TokenizerFile = '' then
    begin
      WriteLn('No T5 tokenizer (spiece.model / tokenizer.json) in ',
        IncludeTrailingPathDelimiter(SnapshotDirs[1]));
      Halt(1);
    end;
    // MusicGen is trained for top-k SAMPLING with guidance 3.0; greedy argmax
    // (--topk 0) collapses into a repetitive drone. A generation_config.json
    // beside the weights seeds these defaults; explicit CLI --flags STILL win.
    GenDefaults := ReadGenerationDefaultsFromDir(
      IncludeTrailingPathDelimiter(SnapshotDirs[0]));
    if GenDefaults.Found then
      WriteLn('Found generation_config.json: seeding sampling defaults from it.');
    Request := CheckpointMusicGenRequest(GenDefaults);
    WriteLn('Prompt: "', ParseStrArg('--prompt', DefaultPrompt), '"');
    WriteLn;
  end
  else
  begin
    SessionOptions := MusicGenPicoFixtureOptions(PicoFixtureDir);
    if not FileExists(SessionOptions.MusicGenWeightsFile) or
       not FileExists(SessionOptions.T5WeightsFile) or
       not FileExists(SessionOptions.EnCodecWeightsFile) then
    begin
      WriteLn('Pico fixtures not found under ', PicoFixtureDir);
      WriteLn('Run from the example directory (examples/MusicGenText), or run');
      WriteLn('  python tools/musicgen_tiny_fixture.py  to (re)generate them.');
      Halt(1);
    end;
    Request := DefaultMusicGenRequest();
    WriteLn('No --download argument: running the self-contained pico demo on');
    WriteLn('the committed RANDOM fixtures (untrained weights, so the clip is');
    WriteLn('NOISE - this exercises the full text->audio wiring end to end).');
    WriteLn('Pass  --download --prompt "..."  to fetch a real checkpoint.');
    WriteLn;
  end;
  // Explicit flags override the mode defaults; an unparsable value gives the
  // pico default.
  if HasFlag('--guidance') then
    Request.GuidanceScale := ParseFloatArg('--guidance', 1.0);
  if HasFlag('--topk') then Request.TopK := ParseIntArg('--topk', 0);
  if HasFlag('--temperature') then
    Request.Temperature := ParseFloatArg('--temperature', 1.0);
  Request.Seconds := ParseFloatArg('--seconds', Request.Seconds);
  Request.UseCache := not HasFlag('--no-cache');
  SessionOptions.Gpu := Gpu;
  SessionOptions.GpuPlatform := ParseIntArg('--gpu-platform', 0);
  SessionOptions.GpuDevice := ParseIntArg('--gpu-device', 0);

  Session := nil;
  EncStates := TNNetVolume.Create;
  Wave := TNNetVolume.Create;
  try
    // ---- OpenCL device selection -------------------------------------------
    // TMusicGenSession resolves the OpenCL platform/device ONCE; the same
    // handle drives both the T5 encoder and the MusicGen decoder. Any failure
    // falls back to CPU with a message. The pico demo's tiny layers fall below
    // the per-layer ShouldOpenCL size threshold, so GPU mainly matters with
    // --download. EnCodec is a hand-rolled conv codec and always runs on CPU.
    Session := TMusicGenSession.Create(SessionOptions);
    if Gpu then
    begin
      if Session.IsOnOpenCL then
        WriteLn('[--gpu: ', Session.ComputeDescription,
          ' - T5 encoder + MusicGen decoder; EnCodec stays on CPU]')
      else
        WriteLn('[--gpu: ', Session.OpenCLProblem, ' - falling back to CPU]');
    end;

    // ---- 0. Build the prompt token ids. ------------------------------------
    if RealMode then
    begin
      TickStart := GetTickCount64;
      Session.LoadTokenizer();
      WriteLn('[time] T5 tokenizer load: ', Elapsed(TickStart));
      Ids := Session.TokenizePrompt(ParseStrArg('--prompt', DefaultPrompt));
      if Length(Ids) = 0 then
      begin
        WriteLn('Prompt tokenized to zero tokens; nothing to condition on.');
        Halt(1);
      end;
    end
    else
      // A fixed pseudo-prompt: ids standing in for a real tokenizer's output.
      Ids := [3, 8, 1, 5, 2];
    EncSeq := Length(Ids);

    // ---- Pick the number of EnCodec frames to generate. --------------------
    if RealMode then
    begin
      if HasFlag('--frames') then
        NumFrames := ParseIntArg('--frames', 6)
      else
        NumFrames := Session.FrameCountForSeconds(Request.Seconds);
      WriteLn('Target length: ', Request.Seconds:0:1, ' s -> ', NumFrames,
        ' frames.');
    end
    else
      NumFrames := ParseIntArg('--frames', 6);

    // ---- 1. Build the T5 text encoder and run it on the prompt ids. --------
    TickStart := GetTickCount64;
    Session.LoadTextEncoder(EncSeq);
    WriteLn('[time] T5 model load (', SessionOptions.T5WeightsFile, '): ',
      Elapsed(TickStart));
    WriteLn('T5 text encoder: ', T5ConfigToString(Session.TextEncoderConfig));
    if ShowSummary then
    begin
      WriteLn;
      WriteLn('== T5 text encoder: weights per layer ==');
      Session.TextEncoder.PrintSummary();
    end;

    Write('Prompt token ids:');
    for i := 0 to EncSeq - 1 do Write(' ', Ids[i]);
    WriteLn;
    TickStart := GetTickCount64;
    Session.EncodeText(Ids, EncStates);
    WriteLn('[time] T5 encoder forward pass: ', Elapsed(TickStart));
    WriteLn('Encoder hidden states: ', EncStates.SizeX, 'x', EncStates.Depth,
      ' (seq x d_model)');
    WriteLn;

    // ---- 2. Build the MusicGen decoder and generate the code stack. --------
    if Session.MusicGenConfig.TextDModel <> EncStates.Depth then
    begin
      WriteLn('FATAL: T5 d_model (', EncStates.Depth, ') != MusicGen ',
        'text_d_model (', Session.MusicGenConfig.TextDModel, ')');
      Halt(1);
    end;
    TickStart := GetTickCount64;
    Session.LoadMusicGenModel(EncSeq, NumFrames);
    WriteLn('[time] MusicGen decoder load (', SessionOptions.MusicGenWeightsFile,
      '): ', Elapsed(TickStart));
    WriteLn(MusicGenConfigToString(Session.MusicGenConfig));
    if ShowSummary then
    begin
      WriteLn;
      WriteLn('== MusicGen decoder: weights per layer ==');
      Session.MusicGenModel.Decoder.PrintSummary();
    end;

    WriteLn('Generating ', NumFrames, ' frames over ',
      Session.MusicGenConfig.NumCodebooks,
      ' codebooks via the delay pattern (conditioned on the T5 prompt)...');
    if Request.TopK > 0 then
      WriteLn('Sampling: weighted top-k = ', Request.TopK, ', temperature = ',
        Request.Temperature:0:2, '.');
    TickStart := GetTickCount64;
    if Request.GuidanceScale > 1.0 then
      // Guidance runs two decoder passes per step against a zeroed text
      // condition; with the cache on, each pass keeps its own KV-cache.
      WriteLn('Classifier-free guidance ON (scale = ',
        Request.GuidanceScale:0:2, ', null = zeroed text condition; KV-cache ',
        IfThen(Request.UseCache, 'on (dual-twin)', 'off'), ').')
    else if Request.UseCache and (Request.TopK <= 0) then
      WriteLn('Decode: greedy with KV-cache incremental decode.')
    else if Request.UseCache then
      WriteLn('Decode: KV-cache incremental decode with sampling.')
    else
      WriteLn('Decode: full re-encode loop (--no-cache).');
    Session.GenerateCodes(EncStates, NumFrames, Request, Codes);
    WriteLn('[time] MusicGen decode (', NumFrames, ' frames): ',
      Elapsed(TickStart));
    // Always print a compact per-codebook health summary: the range, the
    // number of DISTINCT ids used, and the single most-repeated id with its
    // share of frames. A healthy delay-pattern decode uses many distinct ids;
    // a near-constant codebook (distinct=1, or one id dominating) means the
    // greedy/sampled decode COLLAPSED - the conditioning is not steering it -
    // and the audio will be a drone/noise regardless of the codec.
    WriteLn('Code-stack health (', Session.MusicGenConfig.NumCodebooks,
      ' codebooks x ', NumFrames, ' frames, vocab=',
      Session.MusicGenConfig.VocabSize, '):');
    SetLength(CodeHist, Session.MusicGenConfig.VocabSize);
    for k_i := 0 to Session.MusicGenConfig.NumCodebooks - 1 do
    begin
      cmin := MaxInt; cmax := -MaxInt; distinct := 0; modeCount := 0; modeId := 0;
      for i := 0 to Session.MusicGenConfig.VocabSize - 1 do CodeHist[i] := 0;
      for t := 0 to NumFrames - 1 do
      begin
        cid := Codes[k_i][t];
        if (cid >= 0) and (cid < Session.MusicGenConfig.VocabSize) then
        begin
          if CodeHist[cid] = 0 then Inc(distinct);
          Inc(CodeHist[cid]);
          if CodeHist[cid] > modeCount then
          begin modeCount := CodeHist[cid]; modeId := cid; end;
        end;
        if cid < cmin then cmin := cid;
        if cid > cmax then cmax := cid;
      end;
      WriteLn('  cb', k_i, ': range [', cmin, '..', cmax, '], distinct=',
        distinct, '/', NumFrames, ', top id ', modeId, ' x', modeCount,
        ' (', (100.0 * modeCount / NumFrames):0:0, '%)',
        IfThen((distinct <= 2) or (modeCount > NumFrames div 2),
          '  <-- COLLAPSED?', ''));
    end;
    if NumFrames <= 16 then
    begin
      WriteLn('Generated code stack (codebook x frame):');
      for k_i := 0 to Session.MusicGenConfig.NumCodebooks - 1 do
      begin
        Write('  cb', k_i, ':');
        for t := 0 to NumFrames - 1 do Write(' ', Codes[k_i][t]:3);
        WriteLn;
      end;
    end;
    WriteLn;

    // ---- 3. Decode the code stack to a waveform with the EnCodec decoder. --
    TickStart := GetTickCount64;
    Session.LoadCodec();
    WriteLn('[time] EnCodec decoder load (', SessionOptions.EnCodecWeightsFile,
      '): ', Elapsed(TickStart));
    WriteLn('EnCodec decoder: ', EnCodecConfigToString(Session.CodecConfig));
    if Session.Codec.NumCodebooks < Session.MusicGenConfig.NumCodebooks then
    begin
      WriteLn('FATAL: EnCodec has ', Session.Codec.NumCodebooks,
        ' quantizers, fewer than MusicGen K=',
        Session.MusicGenConfig.NumCodebooks);
      Halt(1);
    end;
    TickStart := GetTickCount64;
    Session.DecodeCodes(Codes, Wave);
    WriteLn('[time] EnCodec waveform synthesis: ', Elapsed(TickStart));
    WriteLn('Decoded waveform: ', Wave.Size, ' samples at ',
      Session.SampleRate, ' Hz');

    // ---- 4. Write the clip to a 16-bit PCM WAV. ----------------------------
    SaveVolumeToWav16(Wave, OutWavName, Session.SampleRate);
    WriteLn('Wrote ', OutWavName, ' (', Wave.Size, ' samples, ',
      (Wave.Size / Session.SampleRate):0:2, ' s).');
    WriteLn;
    if RealMode then
      WriteLn('Done: the prompt drove a real T5 encoder + MusicGen decoder + ',
        'EnCodec synthesis.')
    else
      WriteLn('Done (pico demo): full text->audio wiring exercised on random ',
        'weights.');
  finally
    // Frees the networks before the OpenCL handle they reference.
    Session.Free;
    EncStates.Free;
    Wave.Free;
  end;
end.
