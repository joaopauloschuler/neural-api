program Gemma4MultimodalChat;
// Gemma 4 / MedGemma 2 image + audio question answering (neural/neuralgemma4mm):
// the vision tower turns an image into soft tokens, the audio tower a 16 kHz
// clip, both are written over the <|image|> / <|audio|> placeholders of the
// chat prompt, and the int8 text decoder answers by greedy streamed decoding
// (TNNetStreamingDecoder, SeqLen 1, KV cache). The prompt is prefilled in
// windows of --prefill-window ids through twins of the decoder that share its
// weights (Gemma4StreamPrefill); 0 feeds it one id at a time. The window and
// the tail twin default as in ChatTerminal / ChatServer: csDefaultPrefillWindow
// and DefaultPrefillTailWindow (neural/neuraldecode.pas).
//
//   Gemma4MultimodalChat <model_dir> [--image F] [--audio F.wav]
//     [--max-soft 70|140|280|560|1120] [--max-new N] [--prefill-window N]
//     [--prefill-tail-window T] [--fp32] question...
//
// <model_dir> holds model.safetensors, config.json and tokenizer.json of
// google/gemma-4-E2B-it / E4B-it or google/medgemma-2-E4B-it. The image is
// any format FPImage reads (PNG, JPEG, BMP...); the audio a 16-bit PCM WAV
// (resampled to 16 kHz mono, at most 30 s). With no arguments it runs the
// committed pico fixture (tests/fixtures/tiny_gemma4mm.*, random weights:
// the answer ids are noise, the point is the plumbing).
//
// This example is coded by Claude (AI).
{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  Classes, SysUtils, Math, DateUtils, neuralvolume, neuralnetwork,
  neuralsafetensors, neuralpretrained, neuraldecode, neuralhftokenizer,
  neuraldatasets, neuralaudio, neuralgemma4mm;

function FixtureDir(): string;
begin
  Result := 'tests' + DirectorySeparator + 'fixtures' + DirectorySeparator;
  if not FileExists(Result + 'tiny_gemma4mm.safetensors') then
    Result := '..' + DirectorySeparator + '..' + DirectorySeparator + Result;
end;

var
  ModelDir, WeightsPath, ConfigPath, ImagePath, AudioPath, Question: string;
  MaxSoft, MaxNew, i, k, NumSoft, ICur, ACur, Next, TurnEnd, Eos,
    PrefillWindow, TailWindow, Fed, LeftOverIds: integer;
  Fp32, Pico: boolean;
  Cfg: TGemma4MultimodalConfig;
  TextCfg, TwinCfg: TGemma4Config;
  Reader: TNNetSafeTensorsReader;
  Vision: TGemma4VisionTower;
  Audio: TGemma4AudioTower;
  Img, Patches, VisTok, Wave, Mel, AudTok, VisArg, AudArg: TNNetVolume;
  PosX, PosY: TNeuralIntegerArray;
  Mask: TNeuralBooleanArray;
  Tok: TNeuralHFTokenizer;
  Prompt, Text, Printed: string;
  Ids, Answer: TNeuralIntegerArray;
  NN, WindowNN, TailNN: TNNet;
  Dec, WindowDec, TailDec: TNNetStreamingDecoder;
  Sessions: array of TNNetStreamingDecoder;
  StepIn: TNNetVolume;
  T0: TDateTime;

procedure Usage();
begin
  WriteLn('Gemma4MultimodalChat <model_dir> [--image F] [--audio F.wav] ' +
    '[--max-soft N] [--max-new N] [--prefill-window N] ' +
    '[--prefill-tail-window T] [--fp32] question...');
  Halt(2);
end;

function Repeated(const S: string; N: integer): string;
var
  j: integer;
begin
  Result := '';
  for j := 1 to N do Result := Result + S;
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  MaxSoft := 0;
  MaxNew := 128;
  PrefillWindow := csDefaultPrefillWindow;
  TailWindow := 0; // DefaultPrefillTailWindow below
  Fp32 := false;
  ImagePath := '';
  AudioPath := '';
  Question := '';
  Pico := ParamCount = 0;
  if Pico then
  begin
    ModelDir := FixtureDir();
    WeightsPath := ModelDir + 'tiny_gemma4mm.safetensors';
    ConfigPath := ModelDir + 'tiny_gemma4mm_config.json';
    MaxNew := 6;
  end
  else
  begin
    ModelDir := IncludeTrailingPathDelimiter(ParamStr(1));
    WeightsPath := ModelDir + 'model.safetensors';
    ConfigPath := ModelDir + 'config.json';
    i := 2;
    while i <= ParamCount do
    begin
      if (ParamStr(i) = '--image') and (i < ParamCount) then
      begin ImagePath := ParamStr(i + 1); Inc(i); end
      else if (ParamStr(i) = '--audio') and (i < ParamCount) then
      begin AudioPath := ParamStr(i + 1); Inc(i); end
      else if (ParamStr(i) = '--max-soft') and (i < ParamCount) then
      begin MaxSoft := StrToInt(ParamStr(i + 1)); Inc(i); end
      else if (ParamStr(i) = '--max-new') and (i < ParamCount) then
      begin MaxNew := StrToInt(ParamStr(i + 1)); Inc(i); end
      else if (ParamStr(i) = '--prefill-window') and (i < ParamCount) then
      begin PrefillWindow := StrToInt(ParamStr(i + 1)); Inc(i); end
      else if (ParamStr(i) = '--prefill-tail-window') and (i < ParamCount) then
      begin TailWindow := StrToInt(ParamStr(i + 1)); Inc(i); end
      else if ParamStr(i) = '--fp32' then Fp32 := true
      else if Copy(ParamStr(i), 1, 2) = '--' then Usage()
      else
      begin
        if Question <> '' then Question := Question + ' ';
        Question := Question + ParamStr(i);
      end;
      Inc(i);
    end;
    if Question = '' then Usage();
    if (PrefillWindow < 0) or (PrefillWindow = 1) then
    begin
      WriteLn('--prefill-window ', PrefillWindow, ': must be 0 or at least 2');
      Halt(2);
    end;
  end;
  // the tail twin's width, 1 = none: the chat engine's rule
  if (TailWindow < 0) or ((TailWindow > 1) and
     ((PrefillWindow = 0) or (TailWindow >= PrefillWindow))) then
  begin
    WriteLn('--prefill-tail-window ', TailWindow, ': must be 0 (auto), ' +
      '1 (none) or from 2 to below --prefill-window ', PrefillWindow);
    Halt(2);
  end;
  if PrefillWindow = 0 then TailWindow := 1
  else if TailWindow = 0 then
    TailWindow := DefaultPrefillTailWindow(PrefillWindow);

  Cfg := ReadGemma4MultimodalConfigFromJSONFile(ConfigPath);
  if MaxSoft = 0 then MaxSoft := Cfg.VisionSoftTokensPerImage;
  Img := TNNetVolume.Create; Patches := TNNetVolume.Create;
  VisTok := TNNetVolume.Create; Wave := TNNetVolume.Create;
  Mel := TNNetVolume.Create; AudTok := TNNetVolume.Create;
  StepIn := TNNetVolume.Create(1, 1, 1);
  Tok := nil; Vision := nil; Audio := nil; NN := nil; Dec := nil;
  WindowNN := nil; TailNN := nil; WindowDec := nil; TailDec := nil;
  // an empty TNNetVolume is 1x1x1: these say which soft tokens exist
  VisArg := nil; AudArg := nil;
  try
    if Pico then
    begin
      // a 30x20 test pattern and a 0.37 s two-tone clip
      Img.ReSize(30, 20, 3);
      for i := 0 to Img.Size - 1 do Img.FData[i] := (i * 37) mod 256;
      Wave.ReSize(5920, 1, 1);
      for i := 0 to Wave.Size - 1 do
        Wave.FData[i] := 0.4 * Sin(2 * Pi * 440 * i / 16000) +
          0.2 * Sin(2 * Pi * 97 * i / 16000);
      ImagePath := '(test pattern)';
      AudioPath := '(two tones)';
    end
    else
    begin
      if (ImagePath <> '') and
         not LoadImageFromFileIntoVolume(ImagePath, Img) then
        raise Exception.Create('cannot read the image ' + ImagePath);
      if AudioPath <> '' then LoadWavResampledToVolume(AudioPath, Wave, 16000);
    end;

    // ---- towers -> soft tokens ----
    T0 := Now;
    Reader := CreatePretrainedTensorReader(WeightsPath);
    try
      if (ImagePath <> '') and Cfg.HasVision then
        Vision := TGemma4VisionTower.Create(Reader, Cfg);
      if (AudioPath <> '') and Cfg.HasAudio then
        Audio := TGemma4AudioTower.Create(Reader, Cfg);
    finally
      Reader.Free;
    end;
    if (ImagePath <> '') and (Vision = nil) then
      raise Exception.Create('this checkpoint has no vision tower');
    if (AudioPath <> '') and (Audio = nil) then
      raise Exception.Create('this checkpoint has no audio tower');
    if Vision <> nil then
    begin
      Gemma4PreprocessImage(Img, Cfg.Vision.PatchSize, MaxSoft,
        Cfg.Vision.PoolingKernelSize, Patches, PosX, PosY, NumSoft);
      Vision.Encode(Patches, PosX, PosY, VisTok);
      VisArg := VisTok;
      WriteLn(Format('image %s %dx%d -> %d soft tokens', [ImagePath, Img.SizeX,
        Img.SizeY, VisTok.SizeX]));
      FreeAndNil(Vision);
    end;
    if Audio <> nil then
    begin
      Gemma4AudioLogMel(Wave, Mel, Mask);
      Audio.Encode(Mel, Mask, AudTok);
      AudArg := AudTok;
      WriteLn(Format('audio %s %.2f s -> %d soft tokens', [AudioPath,
        Wave.Size / 16000, AudTok.SizeX]));
      FreeAndNil(Audio);
    end;
    WriteLn(Format('towers: %.1f s', [MilliSecondsBetween(Now, T0) / 1000]));

    // ---- prompt: the chat template with the placeholders expanded ----
    TurnEnd := -1;
    Eos := Cfg.Text.EosTokenId;
    if Pico then
    begin
      SetLength(Ids, 0);
      Ids := [2, 5, 7, Cfg.BoiTokenId];
      if VisArg <> nil then
        for i := 1 to VisTok.SizeX do Ids := Concat(Ids, [Cfg.ImageTokenId]);
      Ids := Concat(Ids, [Cfg.EoiTokenId, 9, Cfg.BoaTokenId]);
      if AudArg <> nil then
        for i := 1 to AudTok.SizeX do Ids := Concat(Ids, [Cfg.AudioTokenId]);
      Ids := Concat(Ids, [Cfg.EoaTokenId, 4, 11, 6]);
    end
    else
    begin
      Tok := TNeuralHFTokenizer.Create();
      Tok.LoadFromFile(ModelDir + 'tokenizer.json');
      Prompt := '<bos><|turn>user' + LineEnding;
      if VisArg <> nil then
        Prompt := Prompt + '<|image>' + Repeated('<|image|>', VisTok.SizeX) +
          '<image|>';
      if AudArg <> nil then
        Prompt := Prompt + '<|audio>' + Repeated('<|audio|>', AudTok.SizeX) +
          '<audio|>';
      Prompt := Prompt + Question + '<turn|>' + LineEnding + '<|turn>model' +
        LineEnding;
      Prompt := StringReplace(Prompt, LineEnding, #10, [rfReplaceAll]);
      Ids := Tok.Encode(Prompt);
      Answer := Tok.Encode('<turn|>');
      if Length(Answer) = 1 then TurnEnd := Answer[0];
    end;

    // ---- int8 streamed decoder ----
    T0 := Now;
    NN := BuildGemma4FromSafeTensorsEx(WeightsPath, TextCfg, {SeqLen=}1,
      {pTrainable=}false, ConfigPath, {pQuantizeInt8=}not Fp32 and not Pico);
    NN.SetTrainable(false, {pLowMemory=}false);
    for k := 0 to NN.CountLayers() - 1 do NN.Layers[k].FlushWeightCache();
    // prefill twins: width PrefillWindow and a width-TailWindow tail for the
    // leftover, both borrowing NN's (final, quantized) weights;
    // Gemma4StreamPrefill feeds the ids before the last one to them, so a twin
    // is built only when those ids fill one of its windows
    LeftOverIds := Length(Ids) - 1;
    if (PrefillWindow > 0) and (LeftOverIds >= PrefillWindow) then
    begin
      LeftOverIds := LeftOverIds mod PrefillWindow;
      TwinCfg := TextCfg;
      WindowNN := BuildGemma4FromSafeTensorsWithConfig(WeightsPath, TwinCfg,
        PrefillWindow, {pTrainable=}false, {pQuantizeInt8=}not Fp32 and
        not Pico, NN);
      WindowNN.SetTrainable(false, {pLowMemory=}false);
      for k := 0 to WindowNN.CountLayers() - 1 do
        WindowNN.Layers[k].FlushWeightCache();
    end;
    if (TailWindow > 1) and (LeftOverIds >= TailWindow) then
    begin
      TwinCfg := TextCfg;
      TailNN := BuildGemma4FromSafeTensorsWithConfig(WeightsPath, TwinCfg,
        TailWindow, {pTrainable=}false, {pQuantizeInt8=}not Fp32 and
        not Pico, NN);
      TailNN.SetTrainable(false, {pLowMemory=}false);
      for k := 0 to TailNN.CountLayers() - 1 do
        TailNN.Layers[k].FlushWeightCache();
    end;
    WriteLn(Format('decoder: %.1f s; prompt %d tokens',
      [MilliSecondsBetween(Now, T0) / 1000, Length(Ids)]));
    Dec := TNNetStreamingDecoder.Create(NN, Length(Ids) + MaxNew + 1);
    SetLength(Sessions, 0);
    if WindowNN <> nil then
    begin
      WindowDec := TNNetStreamingDecoder.Create(WindowNN, Length(Ids));
      Sessions := Concat(Sessions, [WindowDec]);
    end;
    if TailNN <> nil then
    begin
      TailDec := TNNetStreamingDecoder.Create(TailNN, Length(Ids));
      Sessions := Concat(Sessions, [TailDec]);
    end;
    Sessions := Concat(Sessions, [Dec]);
    // the layer-graph parallel scheduler, as the chat engine runs by default
    for k := 0 to High(Sessions) do Sessions[k].Parallel := true;
    T0 := Now;
    ICur := 0;
    ACur := 0;
    Fed := Gemma4StreamPrefill(Sessions, Ids, 0, Cfg, VisArg, AudArg, ICur,
      ACur);
    if ((VisArg <> nil) and (ICur <> VisArg.SizeX)) or
       ((AudArg <> nil) and (ACur <> AudArg.SizeX)) then
      raise Exception.Create('the prompt did not use every soft token');
    WriteLn(Format('prefill: %.1f s (%d of %d tokens in windows of %d, ' +
      'tail windows of %d; 1 = no tail twin)', [MilliSecondsBetween(Now, T0) /
      1000, Fed, Length(Ids), PrefillWindow, TailWindow]));

    T0 := Now;
    SetLength(Answer, 0);
    Printed := '';
    for k := 0 to MaxNew - 1 do
    begin
      Next := Dec.Output().GetClassOnPixel(0, 0);
      if (Next = TurnEnd) or (Next = Eos) then break;
      Answer := Concat(Answer, [Next]);
      if Tok <> nil then
      begin
        Text := Tok.Decode(Answer);
        if Copy(Text, 1, Length(Printed)) = Printed then
          Write(Copy(Text, Length(Printed) + 1, MaxInt))
        else Write(Text);
        Printed := Text;
      end
      else Write(Next, ' ');
      StepIn.FData[0] := Next;
      Dec.StepForward(StepIn, Length(Ids) + k);
    end;
    WriteLn;
    WriteLn(Format('decode: %d tokens in %.1f s', [Length(Answer),
      MilliSecondsBetween(Now, T0) / 1000]));
  finally
    Dec.Free; WindowDec.Free; TailDec.Free;
    WindowNN.Free; TailNN.Free; NN.Free; Tok.Free; Vision.Free; Audio.Free;
    Img.Free; Patches.Free; VisTok.Free; Wave.Free; Mel.Free; AudTok.Free;
    StepIn.Free;
  end;
end.
