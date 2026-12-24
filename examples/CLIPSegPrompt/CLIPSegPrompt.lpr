program CLIPSegPrompt;
(*
CLIPSegPrompt: text-prompted ZERO-SHOT segmentation on the CPU end-to-end with
the repo's CLIPSeg importer (BuildCLIPSegFromSafeTensors, neuralpretrained.pas)
-- a "free-text prompt -> dense single-channel mask" import.
CLIPSeg (Lueddecke & Ecker 2022, "Image Segmentation Using Text and Image
Prompts", arXiv:2112.10003; CIDAS/clipseg-rd64-refined) runs an image through a
FROZEN CLIP ViT, taps a few intermediate encoder layers (config.extract_layers),
FiLM-modulates them with the CLIP TEXT embedding of an ARBITRARY prompt, refines
through a small post-norm transformer decoder and upsamples (one or two
ConvTranspose2d) to an HxW logit map: the mask for "whatever the prompt names",
with NO fixed label set.

Heavy REUSE: the frozen CLIP vision tower and text tower are the same pre-LN CLIP
encoder blocks as BuildClipFromSafeTensors; the new code is only the
FiLM-conditioned decoder (TNNetFiLM + a post-norm CLIP-style block + a
DepthToSpace transposed-conv upsample).

USAGE
  ./CLIPSegPrompt model_folder picture "words" [output_prefix]
      Segments a picture with a real checkpoint, for example
      CIDAS/clipseg-rd64-refined. model_folder holds model.safetensors,
      config.json, vocab.json, merges.txt and preprocessor_config.json. The
      words are English, such as "the red car", at most 77 tokens.
  ./CLIPSegPrompt [model.safetensors [config.json]]
      Wiring check on a synthetic image and hand-typed token ids; without
      arguments it uses the random pico fixture tests/fixtures/tiny_clipseg.*.

OUTPUT
  With words: <output_prefix>_mask.png (the probability per pixel, 0..255, at
  the size of the picture) and <output_prefix>_overlay.png (the picture with the
  mask in red). output_prefix is "clipseg" when absent. The program also prints
  the highest probability, the picture share above 0.5, seconds and peak memory.
  Wiring check: clipseg_image.ppm, clipseg_mask.ppm (logit > 0) and an ASCII
  preview of both.

The picture is squeezed to the square size of preprocessor_config.json (352).
The mask has soft edges: the model sees one token per 16x16 pixels of that
square, so an object of a few such cells is easily missed. A name for something
absent can still light up a similar object.

MEMORY
  ( ulimit -v 3145728; ./CLIPSegPrompt model_folder picture "words" )

Coded by Claude (AI).

Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.
*)
{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Classes, Math,
  neuralnetwork, neuralvolume, neuralpretrained, neuralhftokenizer,
  neuralimageresize, neuraldatasets, neuralthread;

const
  cFixtureST  = '../../tests/fixtures/tiny_clipseg.safetensors';
  cFixtureCfg = '../../tests/fixtures/tiny_clipseg_config.json';
  cImageFile  = 'clipseg_image.ppm';
  cMaskFile   = 'clipseg_mask.ppm';

function ToByte(V: TNeuralFloat): byte;
begin
  V := (V + 1) * 0.5;
  if V < 0 then V := 0;
  if V > 1 then V := 1;
  Result := Round(V * 255);
end;

procedure WriteColorPPM(Img: TNNetVolume; const FileName: string);
var
  F: TextFile;
  Bin: TFileStream;
  X, Y, W, H: integer;
  R, G, B: byte;
begin
  W := Img.SizeX; H := Img.SizeY;
  AssignFile(F, FileName); Rewrite(F);
  WriteLn(F, 'P6'); WriteLn(F, W, ' ', H); WriteLn(F, 255);
  CloseFile(F);
  Bin := TFileStream.Create(FileName, fmOpenReadWrite);
  try
    Bin.Seek(0, soEnd);
    for Y := 0 to H - 1 do
      for X := 0 to W - 1 do
      begin
        R := ToByte(Img[X, Y, 0]);
        if Img.Depth > 1 then G := ToByte(Img[X, Y, 1]) else G := R;
        if Img.Depth > 2 then B := ToByte(Img[X, Y, 2]) else B := R;
        Bin.WriteByte(R); Bin.WriteByte(G); Bin.WriteByte(B);
      end;
  finally
    Bin.Free;
  end;
end;

// Binary mask PPM: white where logit > 0, black elsewhere.
procedure WriteMaskPPM(Mask: TNNetVolume; const FileName: string);
var
  F: TextFile;
  Bin: TFileStream;
  X, Y: integer;
  V: byte;
begin
  AssignFile(F, FileName); Rewrite(F);
  WriteLn(F, 'P6'); WriteLn(F, Mask.SizeX, ' ', Mask.SizeY); WriteLn(F, 255);
  CloseFile(F);
  Bin := TFileStream.Create(FileName, fmOpenReadWrite);
  try
    Bin.Seek(0, soEnd);
    for Y := 0 to Mask.SizeY - 1 do
      for X := 0 to Mask.SizeX - 1 do
      begin
        if Mask[X, Y, 0] > 0 then V := 255 else V := 0;
        Bin.WriteByte(V); Bin.WriteByte(V); Bin.WriteByte(V);
      end;
  finally
    Bin.Free;
  end;
end;

procedure AsciiPreview(Img: TNNetVolume);
const cRamp = ' .:-=+*#%@';
var X, Y, idx: integer; v: TNeuralFloat;
begin
  for Y := 0 to Img.SizeY - 1 do
  begin
    for X := 0 to Img.SizeX - 1 do
    begin
      v := Img[X, Y, 0];
      if Img.Depth > 2 then v := (Img[X, Y, 0] + Img[X, Y, 1] + Img[X, Y, 2]) / 3;
      v := (v + 1) * 0.5; if v < 0 then v := 0; if v > 1 then v := 1;
      idx := Round(v * (Length(cRamp) - 1)) + 1;
      Write(cRamp[idx]);
    end;
    WriteLn;
  end;
end;

procedure AsciiMask(Mask: TNNetVolume);
var X, Y: integer;
begin
  for Y := 0 to Mask.SizeY - 1 do
  begin
    for X := 0 to Mask.SizeX - 1 do
      if Mask[X, Y, 0] > 0 then Write('#') else Write('.');
    WriteLn;
  end;
end;

// Deterministic synthetic CPU image in [-1,1] (a smooth blob center-right).
procedure FillImage(Img: TNNetVolume);
var X, Y, C: integer; v: TNeuralFloat;
begin
  for Y := 0 to Img.SizeY - 1 do
    for X := 0 to Img.SizeX - 1 do
      for C := 0 to Img.Depth - 1 do
      begin
        v := Sin((X + C) * 0.8) * 0.5 + Cos(Y * 0.7) * 0.4;
        if v < -1 then v := -1; if v > 1 then v := 1;
        Img[X, Y, C] := v;
      end;
end;

// The token ids of Words between <|startoftext|> and <|endoftext|>, as the
// (TokenCount,1,1) text input. Encode itself does not add those two.
procedure EncodeWords(const ModelFolder, Words: string; TokenIds: TNNetVolume);
var
  Tokenizer: TNeuralHFTokenizer;
  WordIds: TNeuralIntegerArray;
  TokenPos, MaxTokenPos: integer;
begin
  Tokenizer := TNeuralHFTokenizer.Create();
  try
    Tokenizer.LoadCLIPVocabAndMerges(ModelFolder + 'vocab.json',
      ModelFolder + 'merges.txt');
    WordIds := Tokenizer.Encode(Words);
    TokenIds.ReSize(Length(WordIds) + 2, 1, 1);
    TokenIds.FData[0] := Tokenizer.BosId;
    MaxTokenPos := High(WordIds);
    for TokenPos := 0 to MaxTokenPos do
      TokenIds.FData[TokenPos + 1] := WordIds[TokenPos];
    TokenIds.FData[MaxTokenPos + 2] := Tokenizer.EosId;
  finally
    Tokenizer.Free;
  end;
  Write('Token ids:');
  MaxTokenPos := TokenIds.Size - 1;
  for TokenPos := 0 to MaxTokenPos do
    Write(' ', Round(TokenIds.FData[TokenPos]));
  WriteLn;
end;

// Picture blended to pure red by the probability of each pixel (0..1).
procedure BlendMaskInRed(Picture, Probabilities, Overlay: TNNetVolume);
const
  csMaxOpacity = 0.7;
var
  PixelPos, MaxPixelPos: integer;
  Opacity: TNeuralFloat;
begin
  Overlay.Copy(Picture);
  MaxPixelPos := Probabilities.Size - 1;
  for PixelPos := 0 to MaxPixelPos do
  begin
    Opacity := csMaxOpacity * Probabilities.FData[PixelPos];
    Overlay.FData[PixelPos * 3] :=
      Overlay.FData[PixelPos * 3] * (1 - Opacity) + 255 * Opacity;
    Overlay.FData[PixelPos * 3 + 1] := Overlay.FData[PixelPos * 3 + 1] * (1 - Opacity);
    Overlay.FData[PixelPos * 3 + 2] := Overlay.FData[PixelPos * 3 + 2] * (1 - Opacity);
  end;
end;

procedure SavePNG(Image: TNNetVolume; const FileName: string);
begin
  if not SaveImageFromVolumeIntoPNGFile(Image, FileName, {pByteSamples=}true) then
    raise Exception.Create('Cannot write ' + FileName);
  WriteLn('Wrote ', FileName);
end;

procedure SegmentPicture(const ModelFolder, PictureFile, Words,
  OutputPrefix: string);
var
  VisionNet, TextNet, DecoderNet: TNNet;
  Config: TCLIPSegConfig;
  Processor: TClipImageProcessorConfig;
  Picture, Pixels, TokenIds, Logits, Probabilities, Overlay: TNNetVolume;
  PixelPos, MaxPixelPos, SelectedCount: integer;
  StartTime, LoadedTime, DoneTime: QWord;
begin
  VisionNet := nil;
  TextNet := nil;
  DecoderNet := nil;
  Picture := TNNetVolume.Create;
  Pixels := TNNetVolume.Create;
  TokenIds := TNNetVolume.Create;
  Logits := TNNetVolume.Create;
  Probabilities := TNNetVolume.Create;
  Overlay := TNNetVolume.Create;
  try
    StartTime := GetTickCount64();
    if not LoadImageFromFileIntoVolume(PictureFile, Picture) then
      raise Exception.Create('Cannot read ' + PictureFile);
    EncodeWords(ModelFolder, Words, TokenIds);
    Processor := ReadClipImageProcessorConfig(
      ModelFolder + 'preprocessor_config.json');
    ClipPreprocessImage(Picture, Pixels, Processor);
    BuildCLIPSegFromSafeTensors(ModelFolder + 'model.safetensors',
      VisionNet, TextNet, DecoderNet, Config, TokenIds.Size,
      {pTrainable=}false, {ConfigFileName=}'', {pImageSize=}Pixels.SizeX);
    WriteLn(CLIPSegConfigToString(Config));
    LoadedTime := GetTickCount64();
    RunCLIPSeg(VisionNet, TextNet, DecoderNet, Config, Pixels, TokenIds, Logits);
    DoneTime := GetTickCount64();

    TNNetVolume.Sigmoid(Logits.DataPtr, Logits.DataPtr, Logits.Size);
    ResizeImagePIL(Logits, Probabilities, Picture.SizeX, Picture.SizeY,
      irfBilinear);
    SelectedCount := 0;
    MaxPixelPos := Probabilities.Size - 1;
    for PixelPos := 0 to MaxPixelPos do
      if Probabilities.FData[PixelPos] > 0.5 then Inc(SelectedCount);
    WriteLn('"', Words, '": highest probability ',
      Probabilities.GetMax():0:4, ', ',
      100 * SelectedCount / Probabilities.Size:0:1, '% of the picture above 0.5');
    BlendMaskInRed(Picture, Probabilities, Overlay);
    Probabilities.Mul(255);
    SavePNG(Probabilities, OutputPrefix + '_mask.png');
    SavePNG(Overlay, OutputPrefix + '_overlay.png');
    WriteLn('Seconds: ', (LoadedTime - StartTime) / 1000:0:1, ' to load, ',
      (DoneTime - LoadedTime) / 1000:0:1, ' to run. Peak memory: ',
      ProcessStatusKB('VmHWM') div 1024, ' MB');
  finally
    Overlay.Free;
    Probabilities.Free;
    Logits.Free;
    TokenIds.Free;
    Pixels.Free;
    Picture.Free;
    VisionNet.Free;
    TextNet.Free;
    DecoderNet.Free;
  end;
end;

procedure RunWiringCheck();
var
  VisionNet, TextNet, DecoderNet: TNNet;
  Config: TCLIPSegConfig;
  Image, TokenIds, Mask: TNNetVolume;
  STPath, CfgPath: string;
  i, SeqLen: integer;
  // Hand-typed prompt token ids for the pico fixture vocab (real checkpoints:
  // feed your CLIP tokenizer's ids; last id is the eot/argmax token).
  PromptIds: array[0..4] of integer = (0, 7, 11, 4, 29);
begin
  if ParamCount >= 1 then
  begin
    STPath := ParamStr(1);
    if ParamCount >= 2 then CfgPath := ParamStr(2)
    else CfgPath := ExtractFilePath(STPath) + 'config.json';
    WriteLn('Loading CLIPSeg from checkpoint: ', STPath);
  end
  else
  begin
    STPath := cFixtureST;
    CfgPath := cFixtureCfg;
    WriteLn('No checkpoint passed; using the committed pico fixture ' +
      '(random weights -- wiring SMOKE demo).');
  end;

  SeqLen := Length(PromptIds);
  // Build the text tower sized to the prompt length.
  BuildCLIPSegFromSafeTensors(STPath, VisionNet, TextNet, DecoderNet, Config,
    {TextSeqLen=}SeqLen, {pTrainable=}false, CfgPath);
  Image := TNNetVolume.Create(Config.ImageSize, Config.ImageSize,
    Config.NumChannels);
  TokenIds := TNNetVolume.Create(SeqLen, 1, 1);
  Mask := TNNetVolume.Create;
  try
    WriteLn(CLIPSegConfigToString(Config));
    FillImage(Image);
    for i := 0 to SeqLen - 1 do TokenIds.FData[i] := PromptIds[i];
    Write('Prompt token ids: ');
    for i := 0 to SeqLen - 1 do Write(PromptIds[i], ' ');
    WriteLn;

    RunCLIPSeg(VisionNet, TextNet, DecoderNet, Config, Image, TokenIds, Mask);
    WriteLn('Mask logits: ', Mask.SizeX, 'x', Mask.SizeY, 'x', Mask.Depth);

    WriteColorPPM(Image, cImageFile);
    WriteMaskPPM(Mask, cMaskFile);
    WriteLn('Wrote ', cImageFile, ' and ', cMaskFile, '.');

    WriteLn; WriteLn('image:'); AsciiPreview(Image);
    WriteLn; WriteLn('mask (logit > 0 = #):'); AsciiMask(Mask);
  finally
    Image.Free;
    TokenIds.Free;
    Mask.Free;
    VisionNet.Free;
    TextNet.Free;
    DecoderNet.Free;
  end;
end;

var
  OutputPrefix: string;
begin
  if ParamCount < 3 then
    RunWiringCheck()
  else
  begin
    OutputPrefix := 'clipseg';
    if ParamCount >= 4 then OutputPrefix := ParamStr(4);
    SegmentPicture(IncludeTrailingPathDelimiter(ParamStr(1)), ParamStr(2),
      ParamStr(3), OutputPrefix);
  end;
end.
