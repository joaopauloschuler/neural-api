unit TestNeuralAudio;
(*
Tests for neuralaudio.pas WAV I/O.

SaveVolumeToWav16 is the inverse of LoadWav16ToVolume: a synthetic mono
waveform (sine + a touch of deterministic noise) is written to a temp 16-bit
PCM WAV, read back, and asserted to round-trip to within 1 LSB
(1/32767 ~ 3.06e-5). The header is also independently checked to be a
canonical mono 16-bit PCM RIFF/WAVE at the requested sample rate.

The temp file is written under GetTempDir (never the repo tree) and deleted
in the test teardown.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry,
  neuralvolume, neuralaudio;

type
  TTestNeuralAudio = class(TTestCase)
  private
    FTmpWav: string;
  protected
    procedure TearDown; override;
  published
    // Write a synthetic waveform, read it back, assert max abs diff <= 1 LSB.
    procedure TestWavRoundTrip;
    // The emitted header is a canonical mono 16-bit PCM WAV at the given rate.
    procedure TestWavHeader;
    // An empty (zero-length) waveform writes a valid header and reads back 0.
    procedure TestWavEmpty;
    // ReadWav16Header skips other chunks (odd size, a longer fmt), stops at the
    // first sample, counts the frames of a cut file and refuses other files.
    procedure TestReadWav16Header;
    // Forward STFT -> ISTFTOverlapAdd round-trips the interior near-exactly
    // under a perfect-reconstruction Hann window with 75% overlap.
    procedure TestISTFTRoundTrip;
    // ISTFTOverlapAddReIm (radix-2, Bluestein or direct inverse DFT by NFFT)
    // matches the straightforward (NumBins x NFFT) product-table reference,
    // for even and odd, power-of-two and non-power-of-two NFFT.
    procedure TestISTFTReImMatchesProductTable;
    // One TNNetInverseSTFT reused over growing and shrinking frame counts
    // gives the same samples as the free ISTFT functions.
    procedure TestInverseSTFTReuseMatchesFreeFunctions;
    // Resampling 16 kHz -> 16 kHz is a bit-identical passthrough.
    procedure TestResampleIdentity;
    // Output length matches the round(N * target/source) ratio (up and down).
    procedure TestResampleLength;
    // A pure low-frequency sine survives 44.1k -> 16k and 8k -> 16k with its
    // fundamental (zero-crossing rate) preserved within tolerance.
    procedure TestResampleSinePreservesFrequency;
    // The mixed-radix real DFT must agree with the direct O(N*NumBins)
    // evaluation on random frames, including a prime N (no decomposition).
    procedure TestMixedRadixDFTMatchesDirect;
    // SplitTwoFactors returns the balanced factor pair, or fails on a prime.
    procedure TestSplitTwoFactors;
    // The polyphase kernel table must agree with a straightforward per-tap
    // Lanczos evaluation on random signals, over up/down/near-coprime rates.
    procedure TestResampleMatchesDirectKernel;
    // LoadWavResampledToVolume on an 8 kHz WAV returns a 16 kHz volume of the
    // right length, round-tripped through a temp WAV on disk.
    procedure TestLoadWavResampledRoundTrip;
    // ComputeWhisperLogMel skips frames that lie entirely in the zero tail
    // WITHOUT scanning them: the skip must fire for exactly those frames and
    // not one frame earlier, so rows that still overlap the waveform must not
    // collapse to the mel floor.
    procedure TestWhisperLogMelZeroTailSkip;
    // A silent waveform produces one uniform log-mel value everywhere.
    procedure TestWhisperLogMelSilence;
    // ComputeMusicgenMelodyChroma emits a one-hot row per frame and a steady
    // pure tone picks the same chroma in every interior frame (pow2 and non-pow2 NFFT).
    procedure TestMelodyChromaOneHotPureTone;
    // BuildChromaFilterBank rows are the column-L2-normalized Gaussians rolled
    // by 3*(NumChroma div 12): assert the roll and the (weighted) column norms.
    procedure TestChromaFilterBankRollAndNorm;
  end;

implementation

const
  csLSB = 1.0 / 32767.0;

procedure TTestNeuralAudio.TearDown;
begin
  if (FTmpWav <> '') and FileExists(FTmpWav) then
    DeleteFile(FTmpWav);
  FTmpWav := '';
  inherited TearDown;
end;

procedure TTestNeuralAudio.TestWavRoundTrip;
var
  Src, Dst: TNNetVolume;
  N, i, Sr: integer;
  t, v, MaxDiff, d: double;
begin
  FTmpWav := GetTempDir(false) + 'cai_audio_roundtrip_' +
    IntToStr(Random(1000000)) + '.wav';
  N := 4000;
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(1, 1, 1);
  try
    RandSeed := 20260615;
    for i := 0 to N - 1 do
    begin
      t := i / 16000.0;
      // sine at 220 Hz, 0.6 amplitude, plus a little deterministic noise,
      // kept well inside [-1, 1] so no clamping happens.
      v := 0.6 * Sin(2.0 * Pi * 220.0 * t) + 0.05 * (Random - 0.5);
      Src.FData[i] := v;
    end;
    SaveVolumeToWav16(Src, FTmpWav, 16000);
    Sr := LoadWav16ToVolume(FTmpWav, Dst);
    AssertEquals('sample rate round-trips', 16000, Sr);
    AssertEquals('frame count round-trips', N, Dst.Size);
    MaxDiff := 0;
    for i := 0 to N - 1 do
    begin
      d := Abs(Src.FData[i] - Dst.FData[i]);
      if d > MaxDiff then MaxDiff := d;
    end;
    AssertTrue('max abs diff <= 1 LSB (' + FloatToStr(MaxDiff) + ' vs ' +
      FloatToStr(csLSB) + ')', MaxDiff <= csLSB + 1e-9);
  finally
    Src.Free;
    Dst.Free;
  end;
end;

procedure TTestNeuralAudio.TestWavHeader;
var
  Src: TNNetVolume;
  N, i: integer;
  FS: TFileStream;
  Tag: array[0..3] of AnsiChar;
  ChunkSize, SampleRate, ByteRate, DataBytes: longword;
  AudioFormat, NumChannels, BlockAlign, BitsPerSample: word;
begin
  FTmpWav := GetTempDir(false) + 'cai_audio_header_' +
    IntToStr(Random(1000000)) + '.wav';
  N := 100;
  Src := TNNetVolume.Create(N, 1, 1);
  try
    for i := 0 to N - 1 do Src.FData[i] := Sin(i * 0.1);
    SaveVolumeToWav16(Src, FTmpWav, 22050);
    FS := TFileStream.Create(FTmpWav, fmOpenRead or fmShareDenyWrite);
    try
      FS.ReadBuffer(Tag, 4); AssertEquals('RIFF tag', 'RIFF', string(Tag));
      FS.ReadBuffer(ChunkSize, 4);
      AssertEquals('RIFF size', longword(4 + 8 + 16 + 8 + N * 2), ChunkSize);
      FS.ReadBuffer(Tag, 4); AssertEquals('WAVE tag', 'WAVE', string(Tag));
      FS.ReadBuffer(Tag, 4); AssertEquals('fmt tag', 'fmt ', string(Tag));
      FS.ReadBuffer(ChunkSize, 4); AssertEquals('fmt size', longword(16), ChunkSize);
      FS.ReadBuffer(AudioFormat, 2); AssertEquals('PCM format', 1, AudioFormat);
      FS.ReadBuffer(NumChannels, 2); AssertEquals('mono', 1, NumChannels);
      FS.ReadBuffer(SampleRate, 4); AssertEquals('rate', longword(22050), SampleRate);
      FS.ReadBuffer(ByteRate, 4); AssertEquals('byte rate', longword(22050 * 2), ByteRate);
      FS.ReadBuffer(BlockAlign, 2); AssertEquals('block align', 2, BlockAlign);
      FS.ReadBuffer(BitsPerSample, 2); AssertEquals('16-bit', 16, BitsPerSample);
      FS.ReadBuffer(Tag, 4); AssertEquals('data tag', 'data', string(Tag));
      FS.ReadBuffer(DataBytes, 4);
      AssertEquals('data bytes', longword(N * 2), DataBytes);
    finally
      FS.Free;
    end;
  finally
    Src.Free;
  end;
end;

procedure TTestNeuralAudio.TestWavEmpty;
var
  Src, Dst: TNNetVolume;
begin
  FTmpWav := GetTempDir(false) + 'cai_audio_empty_' +
    IntToStr(Random(1000000)) + '.wav';
  Src := TNNetVolume.Create(0, 1, 1);
  Dst := TNNetVolume.Create(1, 1, 1);
  try
    SaveVolumeToWav16(Src, FTmpWav, 16000);
    AssertEquals('empty rate', 16000, LoadWav16ToVolume(FTmpWav, Dst));
    AssertEquals('empty frame count', 0, Dst.Size);
  finally
    Src.Free;
    Dst.Free;
  end;
end;

procedure TTestNeuralAudio.TestReadWav16Header;
const
  csRiff = 'RIFF'#0#0#0#0'WAVE';
  // Stereo, 24000 Hz, 16-bit PCM, after the chunk's size.
  csFormat = #1#0#2#0#$C0#$5D#0#0#0#$77#1#0#4#0#16#0;
  csFmt = 'fmt '#16#0#0#0 + csFormat;
  csData = 'data'#8#0#0#0'abcdefgh';
var
  NumChannels: word;
  SampleRate, FrameCount: longword;
  FirstSampleBytes: string;

  function IsAccepted(const Bytes: string): boolean;
  var
    Stream: TStringStream;
  begin
    Stream := TStringStream.Create(Bytes);
    try
      try
        ReadWav16Header(Stream, 'test', NumChannels, SampleRate, FrameCount);
        FirstSampleBytes := Copy(Bytes, Stream.Position + 1, 4);
        Result := true;
      except
        on Exception do Result := false;
      end;
    finally
      Stream.Free;
    end;
  end;

begin
  AssertTrue('plain header', IsAccepted(csRiff + csFmt + csData));
  AssertEquals('channels', 2, NumChannels);
  AssertEquals('rate', 24000, SampleRate);
  AssertEquals('frames', 2, FrameCount);
  AssertEquals('stops at the first sample', 'abcd', FirstSampleBytes);
  AssertTrue('odd chunk and longer fmt', IsAccepted(csRiff + 'LIST'#3#0#0#0'xyz'#0 +
    'fmt '#18#0#0#0 + csFormat + #0#0 + csData));
  AssertEquals('stops at the first sample after them', 'abcd', FirstSampleBytes);
  AssertTrue('cut file', IsAccepted(csRiff + csFmt + 'data'#8#0#0#0'abcdef'));
  AssertEquals('frames of a cut file', 1, FrameCount);
  AssertFalse('no RIFF', IsAccepted('RIFX' + Copy(csRiff, 5, 8) + csFmt + csData));
  AssertFalse('data before fmt', IsAccepted(csRiff + csData + csFmt));
  AssertFalse('no data', IsAccepted(csRiff + csFmt));
  AssertFalse('empty file', IsAccepted(''));
  AssertFalse('float samples', IsAccepted(csRiff +
    StringReplace(csFmt, #1#0#2, #3#0#2, []) + csData));
  AssertFalse('a chunk larger than the file', IsAccepted(csRiff +
    'LIST'#$F0#$FF#$FF#$FF + csFmt + csData));
end;

// Forward real STFT mirroring neuralaudio's CosTab/SinTab convention exactly:
// Re[k] = sum_t (x[FrameStart+t]*Window[t]) * cos(2*pi*k*t/NFFT)
// Im[k] = sum_t (x[FrameStart+t]*Window[t]) * sin(2*pi*k*t/NFFT)
// (no centering: FrameStart = frame*Hop), periodic Hann analysis window.
// Produces Mag/Phase volumes (NumFrames, 1, NFFT div 2 + 1) consumable by
// ISTFTOverlapAdd. This is the inverse contract under test.
procedure ForwardSTFT(Sig: TNNetVolume; Mag, Phase: TNNetVolume;
  NFFT, Hop: integer);
var
  NumBins, NumFrames, f, k, t, start, src: integer;
  Window: array of double;
  ReAcc, ImAcc, v: double;
begin
  NumBins := NFFT div 2 + 1;
  NumFrames := (Sig.Size - NFFT) div Hop + 1;
  SetLength(Window, NFFT);
  for t := 0 to NFFT - 1 do
    Window[t] := 0.5 - 0.5 * Cos(2.0 * Pi * t / NFFT);
  Mag.ReSize(NumFrames, 1, NumBins);
  Phase.ReSize(NumFrames, 1, NumBins);
  for f := 0 to NumFrames - 1 do
  begin
    start := f * Hop;
    for k := 0 to NumBins - 1 do
    begin
      ReAcc := 0.0;
      ImAcc := 0.0;
      for t := 0 to NFFT - 1 do
      begin
        src := start + t;
        v := Sig.FData[src] * Window[t];
        ReAcc := ReAcc + v * Cos(2.0 * Pi * k * t / NFFT);
        ImAcc := ImAcc + v * Sin(2.0 * Pi * k * t / NFFT);
      end;
      Mag.FData[f * NumBins + k] := Sqrt(ReAcc * ReAcc + ImAcc * ImAcc);
      Phase.FData[f * NumBins + k] := ArcTan2(ImAcc, ReAcc);
    end;
  end;
end;

// Reference inverse overlap-add, written the straightforward way: a full
// (NumBins x NFFT) product twiddle table indexed by BinCnt*NFFT + TapCnt. This
// is the shape neuralaudio's ISTFTOverlapAddReIm had before the index-modulo
// rewrite; it is the oracle for TestISTFTReImMatchesProductTable.
procedure RefISTFTOverlapAddReIm(Re, Im, Wave: TNNetVolume;
  NFFT: integer; HopLength: integer);
var
  NumFrames, NumBins, OutLen: integer;
  FrameCnt, BinCnt, TapCnt, OutIdx, FrameStart: integer;
  frameBase, twPos, reIdx, rowBase, twIdx: integer;
  invNFFT, angStep, ang: double;
  Window, Win2, BinScale, CosTab, SinTab, AccSig, AccEnv: array of double;
  ReVal, ImVal, Sample, WinTap: double;
const
  csEnvEps = 1e-12;
begin
  NumBins := NFFT div 2 + 1;
  invNFFT := 1.0 / NFFT;
  NumFrames := Re.SizeX;
  SetLength(Window, NFFT);
  SetLength(Win2, NFFT);
  for TapCnt := 0 to NFFT - 1 do
  begin
    Window[TapCnt] := 0.5 - 0.5 * Cos(2.0 * Pi * TapCnt / NFFT);
    Win2[TapCnt] := Window[TapCnt] * Window[TapCnt];
  end;
  SetLength(CosTab, NumBins * NFFT);
  SetLength(SinTab, NumBins * NFFT);
  for BinCnt := 0 to NumBins - 1 do
  begin
    rowBase := BinCnt * NFFT;
    angStep := 2.0 * Pi * BinCnt / NFFT;
    for TapCnt := 0 to NFFT - 1 do
    begin
      twIdx := rowBase + TapCnt;
      ang := angStep * TapCnt;
      CosTab[twIdx] := Cos(ang);
      SinTab[twIdx] := Sin(ang);
    end;
  end;
  SetLength(BinScale, NumBins);
  for BinCnt := 0 to NumBins - 1 do
    if (BinCnt = 0) or ((BinCnt = NumBins - 1) and ((NFFT and 1) = 0)) then
      BinScale[BinCnt] := 1.0
    else
      BinScale[BinCnt] := 2.0;
  OutLen := NFFT + (NumFrames - 1) * HopLength;
  SetLength(AccSig, OutLen);
  SetLength(AccEnv, OutLen);
  for OutIdx := 0 to OutLen - 1 do
  begin
    AccSig[OutIdx] := 0.0;
    AccEnv[OutIdx] := 0.0;
  end;
  for FrameCnt := 0 to NumFrames - 1 do
  begin
    FrameStart := FrameCnt * HopLength;
    frameBase := FrameCnt * NumBins;
    for TapCnt := 0 to NFFT - 1 do
    begin
      Sample := 0.0;
      twPos := TapCnt;
      for BinCnt := 0 to NumBins - 1 do
      begin
        reIdx := frameBase + BinCnt;
        ReVal := Re.FData[reIdx];
        ImVal := Im.FData[reIdx];
        Sample := Sample + BinScale[BinCnt] *
          (ReVal * CosTab[twPos] + ImVal * SinTab[twPos]);
        Inc(twPos, NFFT);
      end;
      Sample := Sample * invNFFT;
      WinTap := Window[TapCnt];
      OutIdx := FrameStart + TapCnt;
      AccSig[OutIdx] := AccSig[OutIdx] + Sample * WinTap;
      AccEnv[OutIdx] := AccEnv[OutIdx] + Win2[TapCnt];
    end;
  end;
  Wave.ReSize(OutLen, 1, 1);
  for OutIdx := 0 to OutLen - 1 do
    if AccEnv[OutIdx] > csEnvEps then
      Wave.FData[OutIdx] := AccSig[OutIdx] / AccEnv[OutIdx]
    else
      Wave.FData[OutIdx] := 0.0;
end;

procedure TTestNeuralAudio.TestISTFTReImMatchesProductTable;
const
  csFrames = 5;
var
  NFFTIdx, NFFT, Hop, NumBins, i: integer;
  Re, Im, Got, Want: TNNetVolume;
  MaxDiff, MaxAbs, d: double;
begin
  // NFFT = 16 and 64 (powers of two: the radix-2 inverse path, top bin
  // self-conjugate); NFFT = 9 and 20 (small non-powers of two: the direct
  // inverse DFT, BinCnt*TapCnt wrapping at a non-power-of-two modulus); NFFT =
  // 100, 101 and 400 (the Bluestein plan, even and odd mirrored spectra).
  for NFFTIdx := 0 to 6 do
  begin
    case NFFTIdx of
      0: begin NFFT := 16; Hop := 4; end;
      1: begin NFFT := 9; Hop := 3; end;
      2: begin NFFT := 64; Hop := 16; end;
      3: begin NFFT := 20; Hop := 5; end;
      4: begin NFFT := 100; Hop := 25; end;
      5: begin NFFT := 101; Hop := 25; end;
    else begin NFFT := 400; Hop := 100; end;
    end;
    NumBins := NFFT div 2 + 1;
    Re := TNNetVolume.Create(csFrames, 1, NumBins);
    Im := TNNetVolume.Create(csFrames, 1, NumBins);
    Got := TNNetVolume.Create(1, 1, 1);
    Want := TNNetVolume.Create(1, 1, 1);
    try
      // Deterministic, non-symmetric spectra so every bin/tap pair matters.
      for i := 0 to Re.Size - 1 do
      begin
        Re.FData[i] := Sin(0.7 * i + 0.3) * (1.0 + 0.1 * i);
        Im.FData[i] := Cos(1.1 * i - 0.2) * (1.0 - 0.05 * i);
      end;
      ISTFTOverlapAddReIm(Re, Im, Got, NFFT, Hop);
      RefISTFTOverlapAddReIm(Re, Im, Want, NFFT, Hop);
      AssertEquals('NFFT ' + IntToStr(NFFT) + ': output length',
        Want.Size, Got.Size);
      MaxDiff := 0;
      MaxAbs := 0;
      for i := 0 to Want.Size - 1 do
      begin
        d := Abs(Got.FData[i] - Want.FData[i]);
        if d > MaxDiff then MaxDiff := d;
        d := Abs(Want.FData[i]);
        if d > MaxAbs then MaxAbs := d;
      end;
      // Relative to the reference's own scale: both sides are double-precision
      // DSP landing in float32 storage, so the bound must track the signal.
      AssertTrue('NFFT ' + IntToStr(NFFT) +
        ': ISTFT vs product-table reference ' +
        'max |diff| = ' + FloatToStr(MaxDiff) + ' vs max |want| = ' +
        FloatToStr(MaxAbs), MaxDiff < 1e-5 * (1.0 + MaxAbs));
    finally
      Re.Free;
      Im.Free;
      Got.Free;
      Want.Free;
    end;
  end;
end;

procedure TTestNeuralAudio.TestInverseSTFTReuseMatchesFreeFunctions;
var
  InverseSTFT: TNNetInverseSTFT;
  Re, Im, Got, Want: TNNetVolume;
  NFFTIdx, NFFT, Hop, CallIdx, FrameCount, ElementPos: integer;
  Prefix: string;
begin
  // NFFT 20 (direct inverse DFT) and 16 (radix-2); frame counts 12, 5, 9 make
  // the scratch grow, then shrink, then grow inside its capacity.
  for NFFTIdx := 0 to 1 do
  begin
    if NFFTIdx = 0 then begin NFFT := 20; Hop := 5; end
    else begin NFFT := 16; Hop := 4; end;
    InverseSTFT := TNNetInverseSTFT.Create(NFFT, Hop);
    Re := TNNetVolume.Create(); Im := TNNetVolume.Create();
    Got := TNNetVolume.Create(); Want := TNNetVolume.Create();
    try
      for CallIdx := 0 to 2 do
      begin
        case CallIdx of
          0: FrameCount := 12;
          1: FrameCount := 5;
        else FrameCount := 9;
        end;
        Prefix := 'NFFT ' + IntToStr(NFFT) + ', ' + IntToStr(FrameCount) +
          ' frames: ';
        Re.ReSize(FrameCount, 1, NFFT div 2 + 1);
        Im.ReSize(FrameCount, 1, NFFT div 2 + 1);
        for ElementPos := 0 to Re.Size - 1 do
        begin
          Re.FData[ElementPos] := 1.0 + Sin(0.7 * ElementPos + CallIdx);
          Im.FData[ElementPos] := Cos(1.3 * ElementPos - CallIdx);
        end;
        InverseSTFT.TransformReIm(Re, Im, Got);
        ISTFTOverlapAddReIm(Re, Im, Want, NFFT, Hop);
        AssertEquals(Prefix + 'ReIm length', Want.Size, Got.Size);
        for ElementPos := 0 to Want.Size - 1 do
          AssertEquals(Prefix + 'ReIm sample ' + IntToStr(ElementPos),
            Want.FData[ElementPos], Got.FData[ElementPos], 0);
        // Re as magnitude, Im as phase.
        InverseSTFT.TransformCenteredMagnitudePhase(Re, Im, Got);
        ISTFTCenteredMagnitudePhase(Re, Im, Want, NFFT, Hop);
        AssertEquals(Prefix + 'centred length', Hop * (FrameCount - 1),
          Got.Size);
        AssertEquals(Prefix + 'centred length', Want.Size, Got.Size);
        for ElementPos := 0 to Want.Size - 1 do
          AssertEquals(Prefix + 'centred sample ' + IntToStr(ElementPos),
            Want.FData[ElementPos], Got.FData[ElementPos], 0);
      end;
    finally
      Re.Free; Im.Free; Got.Free; Want.Free;
      InverseSTFT.Free;
    end;
  end;
end;

procedure TTestNeuralAudio.TestISTFTRoundTrip;
const
  csNFFT = 16;
  csHop = csNFFT div 4;   // 75% overlap -> Hann satisfies COLA
  csN = 256;
var
  Sig, Mag, Phase, Rec: TNNetVolume;
  i, lo, hi: integer;
  t, MaxDiff, d: double;
begin
  Sig := TNNetVolume.Create(csN, 1, 1);
  Mag := TNNetVolume.Create(1, 1, 1);
  Phase := TNNetVolume.Create(1, 1, 1);
  Rec := TNNetVolume.Create(1, 1, 1);
  try
    // deterministic sum of two sinusoids, well inside [-1, 1]
    for i := 0 to csN - 1 do
    begin
      t := i / csN;
      Sig.FData[i] := 0.5 * Sin(2.0 * Pi * 5.0 * t) +
                      0.3 * Cos(2.0 * Pi * 11.0 * t);
    end;
    ForwardSTFT(Sig, Mag, Phase, csNFFT, csHop);
    ISTFTOverlapAdd(Mag, Phase, Rec, csNFFT, csHop);

    // Interior only: skip the first/last (NFFT - Hop) samples where the
    // overlap-add envelope is partial (COLA not satisfied at the edges).
    // Tolerance 1e-9: the DSP is all double precision; only TNNetVolume's
    // float32 storage of Mag/Phase/Rec limits the round-trip (~1e-6), so we
    // keep a comfortable 1e-4 bound the float32 path easily clears.
    lo := csNFFT - csHop;
    hi := Rec.Size - (csNFFT - csHop) - 1;
    AssertTrue('reconstruction length covers the interior', hi > lo);
    MaxDiff := 0;
    for i := lo to hi do
    begin
      d := Abs(Sig.FData[i] - Rec.FData[i]);
      if d > MaxDiff then MaxDiff := d;
    end;
    AssertTrue('interior ISTFT round-trip max abs diff < 1e-4 (' +
      FloatToStr(MaxDiff) + ')', MaxDiff < 1e-4);
  finally
    Sig.Free;
    Mag.Free;
    Phase.Free;
    Rec.Free;
  end;
end;

// Counts sign changes (zero crossings) of a mono waveform - twice the
// frequency in cycles per the buffer's duration, robust to amplitude.
function CountZeroCrossings(V: TNNetVolume): integer;
var
  i: integer;
  Prev, Cur: double;
begin
  Result := 0;
  if V.Size < 2 then exit;
  Prev := V.FData[0];
  for i := 1 to V.Size - 1 do
  begin
    Cur := V.FData[i];
    if ((Prev < 0) and (Cur >= 0)) or ((Prev >= 0) and (Cur < 0)) then
      Inc(Result);
    Prev := Cur;
  end;
end;

procedure TTestNeuralAudio.TestResampleIdentity;
var
  Src, Dst: TNNetVolume;
  N, i: integer;
begin
  N := 2000;
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := nil;
  try
    RandSeed := 314159;
    for i := 0 to N - 1 do
      Src.FData[i] := 0.7 * Sin(2.0 * Pi * 300.0 * i / 16000.0)
        + 0.1 * (Random - 0.5);
    Dst := ResampleVolume(Src, 16000, 16000);
    AssertEquals('identity resample length', N, Dst.Size);
    for i := 0 to N - 1 do
      AssertTrue('identity resample is bit-identical at ' + IntToStr(i),
        Src.FData[i] = Dst.FData[i]);
  finally
    Src.Free;
    Dst.Free;
  end;
end;

procedure TTestNeuralAudio.TestResampleLength;
var
  Src, Dst: TNNetVolume;
  N: integer;
begin
  N := 4410;
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := nil;
  try
    // Downsample 44100 -> 16000 : expect round(4410 * 16000/44100) = 1600.
    Dst := ResampleVolume(Src, 44100, 16000);
    AssertEquals('downsample length', Round(N * 16000.0 / 44100.0), Dst.Size);
    AssertEquals('downsample length value', 1600, Dst.Size);
    Dst.Free; Dst := nil;
    // Upsample 8000 -> 16000 : expect exactly 2*N.
    Dst := ResampleVolume(Src, 8000, 16000);
    AssertEquals('upsample length', 2 * N, Dst.Size);
  finally
    Src.Free;
    Dst.Free;
  end;
end;

procedure TTestNeuralAudio.TestResampleSinePreservesFrequency;
var
  Src, Dst: TNNetVolume;
  N, i, ZcSrc, ZcDst: integer;
  ExpectedZc, Tol: double;

  procedure CheckRate(SrcRate, DstRate: integer; Freq: double);
  var DurSec: double; k: integer;
  begin
    DurSec := 0.25; // 250 ms of signal
    N := Round(SrcRate * DurSec);
    Src.ReSize(N, 1, 1);
    for k := 0 to N - 1 do
      Src.FData[k] := Sin(2.0 * Pi * Freq * k / SrcRate);
    ZcSrc := CountZeroCrossings(Src);
    Dst := ResampleVolume(Src, SrcRate, DstRate);
    try
      ZcDst := CountZeroCrossings(Dst);
      // Both should be ~ 2 * Freq * DurSec crossings; allow a couple of edge
      // crossings of slack (the resampled buffer covers the same duration).
      ExpectedZc := 2.0 * Freq * DurSec;
      Tol := 4;
      AssertTrue('src zero-crossings near expected (' + IntToStr(ZcSrc) +
        ' vs ' + FloatToStr(ExpectedZc) + ')', Abs(ZcSrc - ExpectedZc) <= Tol);
      AssertTrue('resampled zero-crossings preserved (' + IntToStr(ZcDst) +
        ' vs src ' + IntToStr(ZcSrc) + ')', Abs(ZcDst - ZcSrc) <= Tol);
    finally
      Dst.Free; Dst := nil;
    end;
  end;

begin
  Src := TNNetVolume.Create(1, 1, 1);
  Dst := nil;
  try
    CheckRate(44100, 16000, 440.0);  // downsample, A4
    CheckRate(8000, 16000, 440.0);   // upsample, A4
  finally
    Src.Free;
    Dst.Free;
  end;
end;

procedure TTestNeuralAudio.TestSplitTwoFactors;
var
  N1, N2: integer;
begin
  AssertTrue('400 splits', SplitTwoFactors(400, N1, N2));
  AssertEquals('400 = 20 * 20 (N1)', 20, N1);
  AssertEquals('400 = 20 * 20 (N2)', 20, N2);
  AssertTrue('512 splits', SplitTwoFactors(512, N1, N2));
  AssertEquals('512 N1', 16, N1);
  AssertEquals('512 N2', 32, N2);
  AssertTrue('36 splits', SplitTwoFactors(36, N1, N2));
  AssertEquals('36 N1', 6, N1);
  AssertEquals('36 N2', 6, N2);
  AssertTrue('30 splits', SplitTwoFactors(30, N1, N2));
  AssertEquals('30 N1', 5, N1);
  AssertEquals('30 N2', 6, N2);
  AssertFalse('101 is prime', SplitTwoFactors(101, N1, N2));
  AssertEquals('prime N1 falls back to N', 101, N1);
  AssertEquals('prime N2 falls back to 1', 1, N2);
end;

procedure TTestNeuralAudio.TestMixedRadixDFTMatchesDirect;
const
  cCases = 6;
  cSizes: array[0..cCases - 1] of integer = (400, 512, 36, 30, 101, 200);
var
  Frame, CosTab, SinTab, ScrRe, ScrIm, Got, Want: array of double;
  CaseCnt, N, NumBins, N1, N2, i, k: integer;
  Diff, MaxDiff, Scale: double;
begin
  RandSeed := 20260726;
  for CaseCnt := 0 to cCases - 1 do
  begin
    N := cSizes[CaseCnt];
    NumBins := N div 2 + 1;
    SetLength(Frame, N);
    SetLength(CosTab, N);
    SetLength(SinTab, N);
    SetLength(ScrRe, N);
    SetLength(ScrIm, N);
    SetLength(Got, NumBins);
    SetLength(Want, NumBins);
    for i := 0 to N - 1 do
    begin
      Frame[i] := Random - 0.5;
      CosTab[i] := Cos(2.0 * Pi * i / N);
      SinTab[i] := Sin(2.0 * Pi * i / N);
    end;
    // Reference: force the direct path with an invalid factor pair.
    RealFramePowerSpectrum(Frame, N, NumBins, 0, 0, CosTab, SinTab,
      ScrRe, ScrIm, Want);
    SplitTwoFactors(N, N1, N2);
    RealFramePowerSpectrum(Frame, N, NumBins, N1, N2, CosTab, SinTab,
      ScrRe, ScrIm, Got);
    // Power of a unit-ish random frame is O(N); compare relative to that.
    Scale := N;
    MaxDiff := 0;
    for k := 0 to NumBins - 1 do
    begin
      Diff := Abs(Got[k] - Want[k]) / Scale;
      if Diff > MaxDiff then MaxDiff := Diff;
    end;
    AssertTrue('mixed-radix matches direct DFT for N=' + IntToStr(N) +
      ' (' + IntToStr(N1) + 'x' + IntToStr(N2) + ', rel max diff ' +
      FloatToStr(MaxDiff) + ')', MaxDiff < 1e-12);
    // Bin 0 is the squared DC sum - an independent closed form.
    Diff := 0;
    for i := 0 to N - 1 do Diff := Diff + Frame[i];
    AssertTrue('DC bin for N=' + IntToStr(N),
      Abs(Got[0] - Diff * Diff) < 1e-9);
  end;
end;

// Independent reference: the textbook per-output-sample windowed-sinc
// evaluation ResampleVolume's polyphase table replaces. Written out longhand
// (no shared helper) so a bug in the table cannot hide behind a shared bug.
procedure DirectLanczosResample(Wave, Dst: TNNetVolume;
  SourceRate, TargetRate: integer);
const
  cA = 4;   // must match neuralaudio's csResampleLanczosA
var
  NIn, NOut, OutCnt, J, JLo, JHi, NInM1: integer;
  Ratio, Cutoff, Center, X, AT, Acc, WSum, W: double;
begin
  NIn := Wave.Size;
  Ratio := TargetRate / SourceRate;
  NOut := Round(NIn * Ratio);
  Dst.ReSize(NOut, 1, 1);
  if (NIn = 0) or (NOut = 0) then Exit;
  NInM1 := NIn - 1;
  if Ratio >= 1.0 then Cutoff := 0.5 else Cutoff := 0.5 * Ratio;
  for OutCnt := 0 to NOut - 1 do
  begin
    Center := OutCnt / Ratio;
    if Ratio >= 1.0 then
    begin
      JLo := Floor(Center) - cA + 1;
      JHi := Floor(Center) + cA;
    end
    else
    begin
      JLo := Floor(Center - cA / Ratio);
      JHi := Ceil(Center + cA / Ratio);
    end;
    Acc := 0.0;
    WSum := 0.0;
    for J := JLo to JHi do
    begin
      if (J < 0) or (J > NInM1) then Continue;
      X := Center - J;
      AT := Abs(X);
      if AT < 1e-12 then
        W := 2.0 * Cutoff
      else if AT >= cA then
        W := 0.0
      else
        W := 2.0 * Cutoff
          * (Sin(2.0 * Pi * Cutoff * X) / (2.0 * Pi * Cutoff * X))
          * (Sin(Pi * X / cA) / (Pi * X / cA));
      if W = 0.0 then Continue;
      Acc := Acc + W * Wave.FData[J];
      WSum := WSum + W;
    end;
    if WSum <> 0.0 then Dst.FData[OutCnt] := Acc / WSum
    else Dst.FData[OutCnt] := 0.0;
  end;
end;

procedure TTestNeuralAudio.TestResampleMatchesDirectKernel;
const
  cCases = 5;
  cSrcRates: array[0..cCases - 1] of integer = (44100, 8000, 22050, 48000, 44101);
  cDstRates: array[0..cCases - 1] of integer = (16000, 16000, 16000, 16000, 16000);
var
  Src, Got, Want: TNNetVolume;
  CaseCnt, i, N: integer;
  Diff, MaxDiff: double;
begin
  RandSeed := 20260726;
  Src := TNNetVolume.Create(1, 1, 1);
  Want := TNNetVolume.Create(1, 1, 1);
  Got := nil;
  try
    for CaseCnt := 0 to cCases - 1 do
    begin
      N := 3000;
      Src.ReSize(N, 1, 1);
      for i := 0 to N - 1 do
        Src.FData[i] := 0.8 * (Random - 0.5)
          + 0.3 * Sin(2.0 * Pi * 220.0 * i / cSrcRates[CaseCnt]);
      DirectLanczosResample(Src, Want, cSrcRates[CaseCnt], cDstRates[CaseCnt]);
      Got := ResampleVolume(Src, cSrcRates[CaseCnt], cDstRates[CaseCnt]);
      try
        AssertEquals('resample length ' + IntToStr(cSrcRates[CaseCnt]),
          Want.Size, Got.Size);
        MaxDiff := 0;
        for i := 0 to Got.Size - 1 do
        begin
          Diff := Abs(Got.FData[i] - Want.FData[i]);
          if Diff > MaxDiff then MaxDiff := Diff;
        end;
        AssertTrue('polyphase matches direct kernel for ' +
          IntToStr(cSrcRates[CaseCnt]) + ' -> ' +
          IntToStr(cDstRates[CaseCnt]) + ' (max diff ' +
          FloatToStr(MaxDiff) + ')', MaxDiff < 1e-5);
      finally
        Got.Free; Got := nil;
      end;
    end;
  finally
    Src.Free;
    Want.Free;
    Got.Free;
  end;
end;

procedure TTestNeuralAudio.TestLoadWavResampledRoundTrip;
var
  Src, Loaded: TNNetVolume;
  N, i, Sr: integer;
begin
  FTmpWav := GetTempDir(false) + 'cai_audio_resample_' +
    IntToStr(Random(1000000)) + '.wav';
  N := 2000; // 0.25 s at 8 kHz
  Src := TNNetVolume.Create(N, 1, 1);
  Loaded := TNNetVolume.Create(1, 1, 1);
  try
    for i := 0 to N - 1 do
      Src.FData[i] := 0.6 * Sin(2.0 * Pi * 300.0 * i / 8000.0);
    SaveVolumeToWav16(Src, FTmpWav, 8000);
    Sr := LoadWavResampledToVolume(FTmpWav, Loaded, 16000);
    AssertEquals('returns target rate', 16000, Sr);
    AssertEquals('resampled length', Round(N * 16000.0 / 8000.0), Loaded.Size);
    AssertEquals('resampled length value', 4000, Loaded.Size);
    // 300 Hz over 0.25 s => ~150 zero crossings, preserved through disk+resample.
    AssertTrue('fundamental preserved through load+resample',
      Abs(CountZeroCrossings(Loaded) - 150) <= 4);
  finally
    Src.Free;
    Loaded.Free;
  end;
end;

procedure TTestNeuralAudio.TestWhisperLogMelZeroTailSkip;
const
  cFrames = 50;                       // 8000 samples of 30 s-style context
  cMels = 20;
  cSigLen = 1600;                     // waveform occupies [0, 1600)
var
  Samples, Mel: TNNetVolume;
  i, f, m: integer;
  MinVal, V, RowMax: double;
begin
  Samples := TNNetVolume.Create(cSigLen, 1, 1);
  Mel := TNNetVolume.Create(1, 1, 1);
  try
    for i := 0 to cSigLen - 1 do
      Samples.FData[i] := 0.5 * Sin(2.0 * Pi * 440.0 * i / 16000.0);
    ComputeWhisperLogMel(Samples, Mel, cMels, cFrames);
    AssertEquals('log-mel frame count', cFrames, Mel.SizeX);
    AssertEquals('log-mel bin count', cMels, Mel.Depth);
    MinVal := Mel.FData[0];
    for i := 0 to Mel.Size - 1 do
      if Mel.FData[i] < MinVal then MinVal := Mel.FData[i];
    // FrameStart = f*160 - 200, so frames from f = 12 on start at or after
    // sample 1600 and are entirely inside the zero tail: floor rows.
    for f := 12 to cFrames - 1 do
      for m := 0 to cMels - 1 do
        AssertEquals('zero-tail row ' + IntToStr(f) + ' is the mel floor',
          MinVal, Mel[f, 0, m], 1e-6);
    // Frame 11 starts at 1560 and still catches 40 signal samples; every frame
    // up to it overlaps the waveform and must NOT have been skipped.
    for f := 0 to 11 do
    begin
      RowMax := -1e30;
      for m := 0 to cMels - 1 do
      begin
        V := Mel[f, 0, m];
        if V > RowMax then RowMax := V;
      end;
      AssertTrue('signal-overlapping row ' + IntToStr(f) +
        ' was not skipped as all-zero', RowMax > MinVal + 1e-4);
    end;
  finally
    Samples.Free;
    Mel.Free;
  end;
end;

procedure TTestNeuralAudio.TestWhisperLogMelSilence;
const
  cFrames = 8;
  cMels = 12;
var
  Samples, Mel: TNNetVolume;
  i: integer;
begin
  Samples := TNNetVolume.Create(400, 1, 1);
  Mel := TNNetVolume.Create(1, 1, 1);
  try
    Samples.Fill(0.0);
    ComputeWhisperLogMel(Samples, Mel, cMels, cFrames);
    // Everything is the mel floor, so the max-8 clamp makes the whole matrix
    // one value: (log10(1e-10) + 4) / 4.
    for i := 0 to Mel.Size - 1 do
      AssertEquals('silence log-mel cell ' + IntToStr(i),
        (-10.0 + 4.0) * 0.25, Mel.FData[i], 1e-9);
  finally
    Samples.Free;
    Mel.Free;
  end;
end;

// Independent reference for the chroma filter bank's HF freq_bins: slot b >= 1
// is NumChroma * log2(sr*b/NFFT / (440/16)).
function ChromaFreqBin(SampleRate, NFFT, NumChroma, b: integer): double;
begin
  Result := NumChroma * Ln((SampleRate * (b / NFFT)) / (440.0 / 16.0)) / Ln(2.0);
end;

procedure TTestNeuralAudio.TestChromaFilterBankRollAndNorm;
const
  cSr = 32000;
  cNFFT = 1024;
  cNumChroma = 12;
  cRollBy = 3;                        // 3 * (NumChroma div 12)
var
  Filt: TNNetVolume;
  NumKept, b, c, ArgMax, Expected: integer;
  FB, Frac, Nearest, ColNorm, W, Tmp, V, MaxVal: double;
begin
  NumKept := cNFFT div 2 + 1;
  Filt := TNNetVolume.Create;
  try
    BuildChromaFilterBank(Filt, cSr, cNFFT, cNumChroma);
    AssertEquals('bank rows', cNumChroma, Filt.SizeX);
    AssertEquals('bank kept bins', NumKept, Filt.Depth);
    for b := 1 to NumKept - 1 do
    begin
      FB := ChromaFreqBin(cSr, cNFFT, cNumChroma, b);
      // Columns are L2-normalized to 1 and then scaled by the Gaussian
      // frequency weighting, so the column norm IS that weight. The roll is a
      // row permutation and leaves the norm untouched.
      Tmp := (FB / cNumChroma - 5.0) / 2.0;
      W := Exp(-0.5 * Tmp * Tmp);
      ColNorm := 0.0;
      MaxVal := -1e30;
      ArgMax := 0;
      for c := 0 to cNumChroma - 1 do
      begin
        V := Filt[c, 0, b];
        ColNorm := ColNorm + V * V;
        if V > MaxVal then
        begin
          MaxVal := V;
          ArgMax := c;
        end;
      end;
      AssertEquals('column ' + IntToStr(b) + ' norm is the freq weighting',
        W, Sqrt(ColNorm), 1e-6);
      // Row c peaks where the wrapped distance to freq_bins is zero, i.e. at
      // chroma (round(freq_bin) - RollBy) mod NumChroma after the roll. Only
      // assert it where the bin is unambiguously near one semitone.
      Nearest := Round(FB);
      Frac := Abs(FB - Nearest);
      if Frac < 0.2 then
      begin
        Expected := (Round(Nearest) - cRollBy) mod cNumChroma;
        while Expected < 0 do Inc(Expected, cNumChroma);
        AssertEquals('column ' + IntToStr(b) + ' peaks at the rolled chroma',
          Expected, ArgMax);
      end;
    end;
  finally
    Filt.Free;
  end;
end;

procedure TTestNeuralAudio.TestMelodyChromaOneHotPureTone;
const
  cSr = 32000;
  cHop = 256;
  cNumChroma = 12;
  cToneBin = 14;                      // the tone sits exactly on FFT bin 14
var
  Samples, Chroma, Filt: TNNetVolume;
  N, i, f, c, NumOnes, Hot, Expected, NFFTIdx, NFFT: integer;
  V, MaxVal, Freq: double;
begin
  N := 16 * cHop;
  // NFFT 1024 runs the radix-2 plan, NFFT 1000 the Bluestein plan.
  for NFFTIdx := 0 to 1 do
  begin
    if NFFTIdx = 0 then NFFT := 1024 else NFFT := 1000;
    Samples := TNNetVolume.Create(N, 1, 1);
    Chroma := TNNetVolume.Create(1, 1, 1);
    Filt := TNNetVolume.Create;
    try
      Freq := cSr * (cToneBin / NFFT);
      for i := 0 to N - 1 do
        Samples.FData[i] := Sin(2.0 * Pi * Freq * i / cSr);
      ComputeMusicgenMelodyChroma(Samples, Chroma, cSr, NFFT, cHop, cNumChroma);
      AssertEquals('chroma frame count', 1 + N div cHop, Chroma.SizeX);
      AssertEquals('chroma depth', cNumChroma, Chroma.Depth);
      // The dominant chroma of a pure tone is the bank's own argmax at that bin.
      BuildChromaFilterBank(Filt, cSr, NFFT, cNumChroma);
      MaxVal := -1e30;
      Expected := 0;
      for c := 0 to cNumChroma - 1 do
      begin
        V := Filt[c, 0, cToneBin];
        if V > MaxVal then
        begin
          MaxVal := V;
          Expected := c;
        end;
      end;
      for f := 0 to Chroma.SizeX - 1 do
      begin
        NumOnes := 0;
        Hot := -1;
        for c := 0 to cNumChroma - 1 do
        begin
          V := Chroma[f, 0, c];
          if V <> 0.0 then
          begin
            Inc(NumOnes);
            Hot := c;
            AssertEquals('NFFT ' + IntToStr(NFFT) + ' chroma frame ' +
              IntToStr(f) + ' one-hot value', 1.0, V, 1e-9);
          end;
        end;
        AssertEquals('NFFT ' + IntToStr(NFFT) + ' chroma frame ' + IntToStr(f) +
          ' has exactly one hot bin', 1, NumOnes);
        // Frames 2..(NumFrames-3) are fully inside the tone (no reflect pad).
        if (f >= 2) and (f <= Chroma.SizeX - 3) then
          AssertEquals('NFFT ' + IntToStr(NFFT) + ' interior chroma frame ' +
            IntToStr(f) + ' picks the tone', Expected, Hot);
      end;
    finally
      Samples.Free;
      Chroma.Free;
      Filt.Free;
    end;
  end;
end;

initialization
  RegisterTest(TTestNeuralAudio);
end.
