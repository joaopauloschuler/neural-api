unit neuralgemma4mm;

(*
neuralgemma4mm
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

// neuralgemma4mm -- the IMAGE and AUDIO inputs of Google's Gemma 4 (model_type
// "gemma4": google/gemma-4-E2B/E4B-it, google/medgemma-2-*), the multimodal
// half of the BuildGemma4FromSafeTensors text decoder.
//
//   image (W,H,3) 0..255
//     -> Gemma4PreprocessImage: aspect-preserving PIL bicubic resize to a
//        multiple of patch*pooling under MaxSoftTokens*pooling^2 patches,
//        /255, 16x16 patches with (x, y) grid positions
//     -> TGemma4VisionTower.Encode: patch embedder (2*(p-0.5) linear + the
//        x and y position tables), N encoder layers (sandwich RMSNorms,
//        clippable q/k/v/o and GeGLU linears, q/k RMSNorm gains, v RMSNorm
//        without gain, attention scaling 1.0, 2-D axial RoPE: x on the first
//        half of each head, y on the second, bidirectional), k x k average
//        pooling by position, * sqrt(hidden), the embed_vision RMSNorm (no
//        gain) + projection to the text hidden size.
//   16 kHz waveform
//     -> Gemma4AudioLogMel: 20 ms Hann frames every 10 ms (semicausal: 10 ms
//        of left zero padding), 512-point |rfft|, 128 HTK mel bins
//        0..8000 Hz, log(mel + 0.001), frames past the samples masked
//     -> TGemma4AudioTower.Encode: two 3x3 stride-2 conv + LayerNorm + ReLU
//        subsampling layers, a linear to hidden, the USM conformer layers
//        (half-step feed-forward, chunked local self-attention with a
//        Transformer-XL relative-position term, per_dim_scale and a logit
//        cap, a GLU + causal depthwise light conv, a second feed-forward),
//        output_proj, the padding rows stripped, the embed_audio RMSNorm (no
//        gain) + projection.
//   Gemma4MultimodalRunLogits: the decoder's token embeddings with the soft
//     tokens written over the <|image|> / <|audio|> placeholder rows (the
//     placeholders themselves read the pad token, as in HF, so the PLE token
//     table sees pad there while the PLE context projection sees the soft
//     tokens), then the rest of the decoder.
//
// The towers run once per image / clip, outside any TNNet: every linear is a
// TNNetPlainOps.PointwiseConv (packed, threaded), the vision attention a
// packed Q.K^T / P.V pair per head and query tile on the shared pool.
// Weights are held in float32 (E4B: ~0.7 GB vision, ~1.2 GB audio).

{$include neuralnetwork.inc}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, Math, fpjson, jsonparser, neuralvolume, neuralnetwork,
  neuralthread, neuralsafetensors, neuralplainops, neuralpretrained,
  neuralaudio, neuralimageresize, neuraldecode;

type
  TGemma4VisionConfig = record
    HiddenSize, IntermediateSize, NumLayers: integer;
    NumHeads, NumKVHeads, HeadDim: integer;
    PatchSize, PoolingKernelSize, PositionEmbeddingSize: integer;
    DefaultOutputLength: integer;  // default_output_length (soft tokens)
    RmsNormEps, RopeTheta: double;
    Standardize: boolean;          // std_bias / std_scale after pooling
  end;

  TGemma4AudioConfig = record
    HiddenSize, NumLayers, NumHeads, ConvKernelSize: integer;
    SubsampleChannels0, SubsampleChannels1: integer;
    OutputProjDims: integer;       // output_proj_dims (embed_audio input)
    ChunkSize, ContextLeft, ContextRight: integer;
    ResidualWeight, LogitCap, RmsNormEps, GradientClipping: double;
    InvalidLogitValue: double;
  end;

  TGemma4MultimodalConfig = record
    Text: TGemma4Config;
    HasVision, HasAudio: boolean;
    Vision: TGemma4VisionConfig;
    Audio: TGemma4AudioConfig;
    ImageTokenId, AudioTokenId, VideoTokenId: integer;
    BoiTokenId, EoiTokenId, BoaTokenId, EoaTokenId: integer;
    VisionSoftTokensPerImage: integer;
  end;

// The composite Gemma 4 config.json: text decoder, vision_config / audio_config
// (absent = HasVision / HasAudio false), special ids; raises on unsupported ones.
function ReadGemma4MultimodalConfigFromJSONFile(
  const FileName: string): TGemma4MultimodalConfig;

// ---------------------------------------------------------------- image ---
// Gemma4ImageProcessor's target size: the largest (H, W), multiples of
// PatchSize*PoolK, keeping the aspect ratio, with at most MaxPatches patches.
procedure Gemma4ImageTargetSize(Height, Width, PatchSize, MaxPatches,
  PoolK: integer; out TargetHeight, TargetWidth: integer);

// Image (W,H,3) RGB 0..255 -> Patches (N,1,3*P*P) in [0,1] in processor order,
// grid PosX/PosY, NumSoftTokens = N / PoolK^2; MaxSoftTokens 70|140|280|560|1120.
procedure Gemma4PreprocessImage(Image: TNNetVolume;
  PatchSize, MaxSoftTokens, PoolK: integer; Patches: TNNetVolume;
  out PosX, PosY: TNeuralIntegerArray; out NumSoftTokens: integer);

// ---------------------------------------------------------------- audio ---
// Gemma4AudioFeatureExtractor: 16 kHz mono Samples (first 30 s) -> Mel (T,1,128)
// and Mask (frame ends on a real sample); PadLeft: pad to 128n samples in front.
procedure Gemma4AudioLogMel(Samples, Mel: TNNetVolume;
  out Mask: TNeuralBooleanArray; PadLeft: boolean = true);

// Soft tokens an audio clip of NumFrames mel frames with Mask yields (the
// processor's placeholder count: two stride-2 halvings of the mask).
function Gemma4AudioSoftTokenCount(const Mask: TNeuralBooleanArray): integer;

type
  // nn.Linear (no bias unless loaded) with Gemma4ClippableLinear's optional
  // input / output clamps (+-inf bounds = no clamp).
  TGemma4ClipLinear = class
  private
    FWeights: TNNetPlainConvWeights;
    FInMin, FInMax, FOutMin, FOutMax: TNeuralFloat;
    FClampIn, FClampOut: boolean;
    FScratch: TNNetVolume;     // the clamped input copy
    FOwnsScratch: boolean;
  public
    // AScratch: a volume shared by the linears of one tower (they run one at
    // a time), so a tower holds one input-sized copy, not one per linear;
    // nil = a private one.
    constructor Create(AScratch: TNNetVolume = nil);
    destructor Destroy(); override;
    procedure Load(Reader: TNNetSafeTensorsReader; const Prefix: string;
      OutFeatures, InFeatures: integer; Tmp: TNNetVolume);
    procedure Run(Ops: TNNetPlainOps; Input, Output: TNNetVolume);
  end;

  TGemma4VisionTower = class
  private
    FConfig: TGemma4VisionConfig;
    FTextHidden: integer;
    FOps: TNNetPlainOps;
    FInputProj, FEmbedProj: TNNetPlainConvWeights;
    FPosTable, FStdBias, FStdScale: TNNetVolume;
    FInNorm, FPostAttnNorm, FPreFFNorm, FPostFFNorm, FQNorm, FKNorm:
      array of TNNetVolume;
    FQ, FK, FV, FO, FGate, FUp, FDown: array of TGemma4ClipLinear;
    FInvFreq: array of TNeuralFloat;
    FH, FT, FQb, FKb, FVb, FAttn, FTmp, FG, FU: TNNetVolume;
    FClipScratch: TNNetVolume;   // shared by the clamped linears
    // Attention job: packed K rows / V^T rows per kv head, per-thread scores.
    FPackedK, FPackedVT: array of TNNetVolume;
    FScores: array of TNNetVolume;
    FJobN, FJobTiles: integer;
    procedure AttentionJob(Index, ThreadNum: integer);
    procedure Attention();
    // RopeCos / RopeSin: [token][x | y][head_dim / 4] angle tables of Encode.
    procedure ApplyRope(V: TNNetVolume; const RopeCos, RopeSin: array of double);
  public
    constructor Create(Reader: TNNetSafeTensorsReader;
      const Config: TGemma4MultimodalConfig; pThreaded: boolean = true);
    destructor Destroy(); override;
    // Patches (N,1,3*P*P) and their grid positions (Gemma4PreprocessImage)
    // -> SoftTokens (N/k^2, 1, text hidden), the embed_vision output.
    procedure Encode(Patches: TNNetVolume; const PosX, PosY: array of integer;
      SoftTokens: TNNetVolume);
    property Config: TGemma4VisionConfig read FConfig;
  end;

  TGemma4AudioTower = class
  private
    FConfig: TGemma4AudioConfig;
    FTextHidden: integer;
    FOps: TNNetPlainOps;
    FClipScratch: TNNetVolume;       // shared by the clamped linears
    FConv0, FConv1: TNNetVolume;     // packed [Cout][3][3][Cin] rows
    FNorm0, FNorm1: TNNetVolume;
    FInputProj, FOutputProj, FEmbedProj: TNNetPlainConvWeights;
    FFF1Pre, FFF1Post, FFF2Pre, FFF2Post, FPreAttn, FPostAttn, FNormOut,
      FConvPre, FConvNorm, FPerDimScale, FDepthwise, FRelK: array of TNNetVolume;
    FFF1a, FFF1b, FFF2a, FFF2b, FQ, FK, FV, FPost, FLinStart, FLinEnd:
      array of TGemma4ClipLinear;
    FX, FT, FT2, FQb, FKb, FVb, FAttn, FTmp: TNNetVolume;
    // conv job
    FJobIn, FJobOut, FJobW: TNNetVolume;
    FJobTIn, FJobFIn, FJobCin, FJobTOut, FJobFOut, FJobCout: integer;
    FPatch: array of TNNetVolume;
    procedure ConvJob(Index, ThreadNum: integer);
    procedure Conv2DStride2(Input, Output, PackedW: TNNetVolume;
      TIn, FIn, Cin, Cout: integer; out TOut, FOut: integer);
    procedure FeedForward(L: integer; FirstHalf: boolean);
    procedure SelfAttention(L: integer; const Valid: TNeuralBooleanArray);
    procedure LightConv(L: integer);
  public
    constructor Create(Reader: TNNetSafeTensorsReader;
      const Config: TGemma4MultimodalConfig; pThreaded: boolean = true);
    destructor Destroy(); override;
    // Mel (T,1,mel bins) + Mask (Gemma4AudioLogMel) -> SoftTokens (valid
    // tokens, 1, text hidden), the embed_audio output of the unpadded rows.
    procedure Encode(Mel: TNNetVolume; const Mask: TNeuralBooleanArray;
      SoftTokens: TNNetVolume);
    property Config: TGemma4AudioConfig read FConfig;
  end;

// Logits (SeqLen,1,vocab) of TextNet on TokenIds, the k-th image / audio
// placeholder given row k of ImageTokens / AudioTokens (counts must match).
procedure Gemma4MultimodalRunLogits(TextNet: TNNet;
  const TokenIds: array of integer; const Config: TGemma4MultimodalConfig;
  ImageTokens, AudioTokens, Logits: TNNetVolume);

// Arms the placeholders of TokenIds[FirstPos..FirstPos+Count-1] on Embedding as
// row overrides from the cursors, all or none (else raises); returns the count.
function Gemma4ArmSoftTokens(Embedding: TNNetEmbedding;
  const TokenIds: array of integer; FirstPos, Count: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer): integer;

// Several images (or clips) in one prompt: their soft tokens in prompt order,
// one row block per part, into Dest; all parts must share the hidden size.
procedure Gemma4ConcatSoftTokens(const Parts: array of TNNetVolume;
  Dest: TNNetVolume);

// One streamed window of a multimodal prompt through a SeqLen-W decoder
// session (Count = the net's input width W, usually 1): ids
// TokenIds[FirstPos..FirstPos+Count-1] at absolute position FirstPos, the
// placeholders fed as pad and their embedding rows replaced by the next soft
// tokens (Gemma4ArmSoftTokens), in one ordinary StepForward. ToHidden stops
// at the LM-head input (prefill steps nobody reads). Equals
// Session.StepForward on a window without placeholders.
procedure Gemma4StreamStep(Session: TNNetStreamingDecoder;
  const TokenIds: array of integer; FirstPos, Count: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer; ToHidden: boolean = false);

// Feeds TokenIds[FirstPos..] to twins widest first, then the SeqLen-1 last session
// (0..FirstPos-1 in, logits out; a raise restores it and the cursors); returns twin ids.
function Gemma4StreamPrefill(const Sessions: array of TNNetStreamingDecoder;
  const TokenIds: array of integer; FirstPos: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer;
  Snap: TNNetDecoderSessionSnapshot = nil): integer;

// True for the image / audio / video placeholder ids of Config.
function Gemma4IsPlaceholder(const Config: TGemma4MultimodalConfig;
  Id: integer): boolean;

implementation

procedure MMError(const Msg: string);
begin
  raise EPretrainedImportError.Create('Gemma4 multimodal: ' + Msg);
end;

// ------------------------------------------------------------------ config

function ReadGemma4MultimodalConfigFromJSONFile(
  const FileName: string): TGemma4MultimodalConfig;
var
  Lines: TStringList;
  Root: TJSONData;
  Obj, V, A: TJSONObject;
  D: TJSONData;
  S: string;

  function IntOf(O: TJSONObject; const Key: string; Def: integer): integer;
  var X: TJSONData;
  begin
    X := O.Find(Key);
    if (X = nil) or (X.JSONType = jtNull) then Result := Def
    else Result := X.AsInteger;
  end;

  function FloatOf(O: TJSONObject; const Key: string; Def: double): double;
  var X: TJSONData;
  begin
    X := O.Find(Key);
    if (X = nil) or (X.JSONType = jtNull) then Result := Def
    else Result := X.AsFloat;
  end;

  function StrOf(O: TJSONObject; const Key, Def: string): string;
  var X: TJSONData;
  begin
    X := O.Find(Key);
    if (X = nil) or (X.JSONType = jtNull) then Result := Def
    else Result := X.AsString;
  end;

begin
  Result := Default(TGemma4MultimodalConfig);
  Result.Text := ReadGemma4ConfigFromJSONFile(FileName);
  Lines := TStringList.Create;
  try
    Lines.LoadFromFile(FileName);
    RaiseIfJSONNestsTooDeep(Lines.Text, FileName, EPretrainedImportError);
    Root := GetJSON(Lines.Text);
  finally
    Lines.Free;
  end;
  try
    if not (Root is TJSONObject) then MMError('config is not an object.');
    Obj := TJSONObject(Root);
    Result.ImageTokenId := IntOf(Obj, 'image_token_id', 258880);
    Result.AudioTokenId := IntOf(Obj, 'audio_token_id', 258881);
    Result.VideoTokenId := IntOf(Obj, 'video_token_id', 258884);
    Result.BoiTokenId := IntOf(Obj, 'boi_token_id', 255999);
    Result.EoiTokenId := IntOf(Obj, 'eoi_token_id', 258882);
    Result.BoaTokenId := IntOf(Obj, 'boa_token_id', 256000);
    Result.EoaTokenId := IntOf(Obj, 'eoa_token_id',
      IntOf(Obj, 'eoa_token_index', 258883));
    Result.VisionSoftTokensPerImage :=
      IntOf(Obj, 'vision_soft_tokens_per_image', 280);
    D := Obj.Find('vision_config');
    if (D <> nil) and (D is TJSONObject) then
    begin
      V := TJSONObject(D);
      Result.HasVision := true;
      with Result.Vision do
      begin
        HiddenSize := IntOf(V, 'hidden_size', 768);
        IntermediateSize := IntOf(V, 'intermediate_size', 3072);
        NumLayers := IntOf(V, 'num_hidden_layers', 16);
        NumHeads := IntOf(V, 'num_attention_heads', 12);
        NumKVHeads := IntOf(V, 'num_key_value_heads', NumHeads);
        HeadDim := IntOf(V, 'head_dim', HiddenSize div NumHeads);
        PatchSize := IntOf(V, 'patch_size', 16);
        PoolingKernelSize := IntOf(V, 'pooling_kernel_size', 3);
        PositionEmbeddingSize := IntOf(V, 'position_embedding_size', 10240);
        DefaultOutputLength := IntOf(V, 'default_output_length', 280);
        RmsNormEps := FloatOf(V, 'rms_norm_eps', 1e-6);
        RopeTheta := 100;
        D := V.Find('rope_parameters');
        if (D <> nil) and (D is TJSONObject) then
          RopeTheta := FloatOf(TJSONObject(D), 'rope_theta', 100);
        D := V.Find('standardize');
        Standardize := (D <> nil) and (D.JSONType = jtBoolean) and D.AsBoolean;
        S := StrOf(V, 'hidden_activation', 'gelu_pytorch_tanh');
        if S <> 'gelu_pytorch_tanh' then
          MMError('vision hidden_activation "' + S + '" is not supported.');
        if (HeadDim mod 4) <> 0 then
          MMError('vision head_dim must be a multiple of 4 (2-D RoPE).');
        if (NumHeads mod NumKVHeads) <> 0 then
          MMError('vision heads must be a multiple of the kv heads.');
      end;
      // HF then lets image soft tokens attend each other bidirectionally in
      // the sliding layers; the imported decoder is causal everywhere.
      D := Obj.Find('text_config');
      if (D <> nil) and (D is TJSONObject) and
         (StrOf(TJSONObject(D), 'use_bidirectional_attention', '') = 'vision') then
        MMError('text_config.use_bidirectional_attention = "vision" is not ' +
          'supported (the decoder is causal).');
    end;
    D := Obj.Find('audio_config');
    if (D <> nil) and (D is TJSONObject) then
    begin
      A := TJSONObject(D);
      Result.HasAudio := true;
      with Result.Audio do
      begin
        HiddenSize := IntOf(A, 'hidden_size', 1024);
        NumLayers := IntOf(A, 'num_hidden_layers', 12);
        NumHeads := IntOf(A, 'num_attention_heads', 8);
        ConvKernelSize := IntOf(A, 'conv_kernel_size', 5);
        SubsampleChannels0 := 128;
        SubsampleChannels1 := 32;
        D := A.Find('subsampling_conv_channels');
        if (D <> nil) and (D is TJSONArray) and (TJSONArray(D).Count = 2) then
        begin
          SubsampleChannels0 := TJSONArray(D).Items[0].AsInteger;
          SubsampleChannels1 := TJSONArray(D).Items[1].AsInteger;
        end;
        OutputProjDims := IntOf(A, 'output_proj_dims', 1536);
        ChunkSize := IntOf(A, 'attention_chunk_size', 12);
        ContextLeft := IntOf(A, 'attention_context_left', 13);
        ContextRight := IntOf(A, 'attention_context_right', 0);
        ResidualWeight := FloatOf(A, 'residual_weight', 0.5);
        LogitCap := FloatOf(A, 'attention_logit_cap', 50);
        RmsNormEps := FloatOf(A, 'rms_norm_eps', 1e-6);
        GradientClipping := FloatOf(A, 'gradient_clipping', 1e10);
        if GradientClipping > MaxSingle then GradientClipping := MaxSingle;
        InvalidLogitValue :=
          FloatOf(A, 'attention_invalid_logits_value', -1e9);
        S := StrOf(A, 'hidden_act', 'silu');
        if S <> 'silu' then
          MMError('audio hidden_act "' + S + '" is not supported.');
        if (HiddenSize mod NumHeads) <> 0 then
          MMError('audio hidden_size must be a multiple of the heads.');
      end;
    end;
  finally
    Root.Free;
  end;
end;

// ------------------------------------------------------------- helpers

function FPtr(V: TNNetVolume; Pos: integer = 0): TNeuralFloatArrPtr;
  {$IFDEF Release} inline; {$ENDIF}
begin
  Result := TNeuralFloatArrPtr(V.GetRawPtr(Pos));
end;

// Rows of V (Rows, 1, Width) RMS-normalized in place (Gemma4RMSNorm:
// x * (mean(x^2) + eps)^-0.5 [* w]), over groups of GroupSize channels.
procedure RMSNormRows(V: TNNetVolume; GroupSize: integer; Eps: double;
  Gain: TNNetVolume);
var
  Base, G, Groups, i: integer;
  Sum, Inv: double;
  P: TNeuralFloatArrPtr;
begin
  Groups := V.Size div GroupSize;
  P := FPtr(V);
  for G := 0 to Groups - 1 do
  begin
    Base := G * GroupSize;
    Sum := 0;
    for i := 0 to GroupSize - 1 do Sum := Sum + Sqr(double(P^[Base + i]));
    Inv := 1 / Sqrt(Sum / GroupSize + Eps);
    if Gain <> nil then
      for i := 0 to GroupSize - 1 do
        P^[Base + i] := P^[Base + i] * Inv * Gain.FData[i]
    else
      for i := 0 to GroupSize - 1 do
        P^[Base + i] := P^[Base + i] * Inv;
  end;
end;

procedure ClampVolume(V: TNNetVolume; Lo, Hi: TNeuralFloat);
var
  i: integer;
begin
  for i := 0 to V.Size - 1 do
    if V.FData[i] < Lo then V.FData[i] := Lo
    else if V.FData[i] > Hi then V.FData[i] := Hi;
end;

// Gate := gelu_pytorch_tanh(Gate) * Up; Scratch takes the tanh argument (one
// vectorized tanh pass instead of a scalar Tanh per element).
procedure GeluTanhMul(Gate, Up, Scratch: TNNetVolume);
const
  cSqrt2OverPi = 0.7978845608028654;
  cCubic = 0.044715;
var
  i, N: integer;
  G, T: TNeuralFloatArrPtr;
begin
  N := Gate.Size;
  Scratch.Copy(Gate);
  G := FPtr(Gate);
  T := FPtr(Scratch);
  TNNetVolume.Mul(T, T, N);                          // g^2
  TNNetVolume.Mul(T, G, N);                          // g^3
  TNNetVolume.Mul(T, cSqrt2OverPi * cCubic, N);
  TNNetVolume.MulAdd(T, G, cSqrt2OverPi, N);         // sqrt(2/pi)(g + c g^3)
  TNNetVolume.Tanh(T, T, N);
  for i := 0 to N - 1 do
    G^[i] := 0.5 * G^[i] * (1 + T^[i]) * Up.FData[i];
end;

// V := V * sigmoid(V) (SiLU) in place; Scratch receives the sigmoid.
procedure SiLUInPlace(V, Scratch: TNNetVolume);
begin
  Scratch.Copy(V);
  TNNetVolume.Sigmoid(FPtr(Scratch), FPtr(Scratch), V.Size);
  TNNetVolume.Mul(FPtr(V), FPtr(Scratch), V.Size);
end;

function SoftPlus(X: double): double;
begin
  if X > 30 then Result := X
  else Result := Ln(1 + Exp(X));
end;

// The stored name of Name: "model." + Name (composite checkpoint) or Name;
// raises when neither exists.
function FindName(Reader: TNNetSafeTensorsReader; const Name: string): string;
begin
  if Reader.HasTensor('model.' + Name) then Result := 'model.' + Name
  else if Reader.HasTensor(Name) then Result := Name
  else
  begin
    MMError('missing tensor "' + Name + '".');
    Result := '';
  end;
end;

procedure LoadVec(Reader: TNNetSafeTensorsReader; const Name: string;
  Dest: TNNetVolume; ExpectSize: integer);
begin
  Reader.LoadTensorFlat(FindName(Reader, Name), Dest);
  if Dest.Size <> ExpectSize then
    MMError('tensor "' + Name + '" has ' + IntToStr(Dest.Size) +
      ' elements, expected ' + IntToStr(ExpectSize) + '.');
end;

function NewVec(Reader: TNNetSafeTensorsReader; const Name: string;
  ExpectSize: integer): TNNetVolume;
begin
  Result := TNNetVolume.Create();
  try
    LoadVec(Reader, Name, Result, ExpectSize);
  except
    Result.Free;
    raise;
  end;
end;

function NewLinear(Reader: TNNetSafeTensorsReader; const Name: string;
  OutF, InF: integer; Tmp: TNNetVolume; const BiasName: string = ''):
  TNNetPlainConvWeights;
var
  B: TNNetVolume;
begin
  LoadVec(Reader, Name, Tmp, OutF * InF);
  B := nil;
  if BiasName <> '' then B := NewVec(Reader, BiasName, OutF);
  try
    Result := TNNetPlainConvWeights.Create();
    try
      Result.LoadTorchConv1D(Tmp, B, OutF, InF, 1);
    except
      Result.Free;
      raise;
    end;
  finally
    B.Free;
  end;
end;

// --------------------------------------------------------- clip linear

constructor TGemma4ClipLinear.Create(AScratch: TNNetVolume);
begin
  inherited Create();
  FOwnsScratch := AScratch = nil;
  if FOwnsScratch then FScratch := TNNetVolume.Create()
  else FScratch := AScratch;
end;

destructor TGemma4ClipLinear.Destroy();
begin
  FWeights.Free;
  if FOwnsScratch then FScratch.Free;
  inherited Destroy();
end;

procedure TGemma4ClipLinear.Load(Reader: TNNetSafeTensorsReader;
  const Prefix: string; OutFeatures, InFeatures: integer; Tmp: TNNetVolume);

  function Bound(const Suffix: string; Def: TNeuralFloat): TNeuralFloat;
  var
    N: string;
  begin
    N := Prefix + Suffix;
    if Reader.HasTensor('model.' + N) or Reader.HasTensor(N) then
    begin
      LoadVec(Reader, N, Tmp, 1);
      Result := Tmp.FData[0];
    end
    else Result := Def;
  end;

begin
  FWeights := NewLinear(Reader, Prefix + 'linear.weight', OutFeatures,
    InFeatures, Tmp);
  FInMin := Bound('input_min', -Infinity);
  FInMax := Bound('input_max', Infinity);
  FOutMin := Bound('output_min', -Infinity);
  FOutMax := Bound('output_max', Infinity);
  FClampIn := (FInMin > -MaxSingle) or (FInMax < MaxSingle);
  FClampOut := (FOutMin > -MaxSingle) or (FOutMax < MaxSingle);
end;

procedure TGemma4ClipLinear.Run(Ops: TNNetPlainOps; Input,
  Output: TNNetVolume);
begin
  if FClampIn then
  begin
    FScratch.Copy(Input);
    ClampVolume(FScratch, FInMin, FInMax);
    Ops.PointwiseConv(FScratch, Output, FWeights);
  end
  else Ops.PointwiseConv(Input, Output, FWeights);
  if FClampOut then ClampVolume(Output, FOutMin, FOutMax);
end;

// ---------------------------------------------------------------- image

procedure Gemma4ImageTargetSize(Height, Width, PatchSize, MaxPatches,
  PoolK: integer; out TargetHeight, TargetWidth: integer);
var
  Factor: double;
  SideMult, MaxSide: integer;
begin
  Factor := Sqrt((double(MaxPatches) * PatchSize * PatchSize) /
    (double(Height) * Width));
  SideMult := PoolK * PatchSize;
  TargetHeight := Floor(Factor * Height / SideMult) * SideMult;
  TargetWidth := Floor(Factor * Width / SideMult) * SideMult;
  if (TargetHeight = 0) and (TargetWidth = 0) then
    MMError('image resizes to 0 x 0.');
  MaxSide := (MaxPatches div (PoolK * PoolK)) * SideMult;
  if TargetHeight = 0 then
  begin
    TargetHeight := SideMult;
    TargetWidth := Min(Floor(Width / Height) * SideMult, MaxSide);
  end
  else if TargetWidth = 0 then
  begin
    TargetWidth := SideMult;
    TargetHeight := Min(Floor(Height / Width) * SideMult, MaxSide);
  end;
  if int64(TargetHeight) * TargetWidth >
     int64(MaxPatches) * PatchSize * PatchSize then
    MMError('image target size exceeds the patch budget.');
end;

procedure Gemma4PreprocessImage(Image: TNNetVolume;
  PatchSize, MaxSoftTokens, PoolK: integer; Patches: TNNetVolume;
  out PosX, PosY: TNeuralIntegerArray; out NumSoftTokens: integer);
var
  Work: TNNetVolume;
  TH, TW, GW, GH, PX, PY, R, C, Ch, N, Row: integer;
  Src: TNNetVolume;
begin
  if Image.Depth <> 3 then MMError('the image must have 3 channels.');
  if (MaxSoftTokens <> 70) and (MaxSoftTokens <> 140) and
     (MaxSoftTokens <> 280) and (MaxSoftTokens <> 560) and
     (MaxSoftTokens <> 1120) then
    MMError('MaxSoftTokens ' + IntToStr(MaxSoftTokens) +
      ' is not one of 70, 140, 280, 560, 1120.');
  Gemma4ImageTargetSize(Image.SizeY, Image.SizeX, PatchSize,
    MaxSoftTokens * PoolK * PoolK, PoolK, TH, TW);
  Work := TNNetVolume.Create();
  try
    if (TH <> Image.SizeY) or (TW <> Image.SizeX) then
    begin
      ResizeImagePIL(Image, Work, TW, TH, irfBicubic, {RoundToBytes=}true);
      Src := Work;
    end
    else Src := Image;
    GW := TW div PatchSize;
    GH := TH div PatchSize;
    N := GW * GH;
    Patches.ReSize(N, 1, 3 * PatchSize * PatchSize);
    SetLength(PosX, N);
    SetLength(PosY, N);
    Row := 0;
    for PY := 0 to GH - 1 do
      for PX := 0 to GW - 1 do
      begin
        PosX[Row] := PX;
        PosY[Row] := PY;
        for R := 0 to PatchSize - 1 do
          for C := 0 to PatchSize - 1 do
            for Ch := 0 to 2 do
              Patches.FData[(Row * PatchSize * PatchSize +
                R * PatchSize + C) * 3 + Ch] :=
                Src.FData[Src.GetRawPos(PX * PatchSize + C,
                  PY * PatchSize + R, Ch)] / 255;
        Inc(Row);
      end;
    NumSoftTokens := N div (PoolK * PoolK);
  finally
    Work.Free;
  end;
end;

// ---------------------------------------------------------------- audio

const
  csG4SampleRate = 16000;
  csG4FrameLength = 320;
  csG4Hop = 160;
  csG4FFT = 512;
  csG4Mels = 128;
  csG4MaxSamples = 480000;

function HzToMelHTK(F: double): double;
begin
  Result := 2595 * Log10(1 + F / 700);
end;

function MelToHzHTK(M: double): double;
begin
  Result := 700 * (Power(10, M / 2595) - 1);
end;

procedure Gemma4AudioLogMel(Samples, Mel: TNNetVolume;
  out Mask: TNeuralBooleanArray; PadLeft: boolean);
var
  NumBins, NSamples, Padded, Total, NumFrames, F, i, K, M, Start: integer;
  Offset: integer;
  Wave: array of double;
  Valid: array of boolean;
  Frame, CosTab, SinTab, ScrRe, ScrIm, Power, Window: array of double;
  FilterFreqs: array of double;
  Bank: array of double;  // [K][M]
  MelMin, MelMax, Fft, Down, Up, Acc: double;
  N1, N2: integer;
begin
  NumBins := csG4FFT div 2 + 1;
  NSamples := Min(Samples.Size, csG4MaxSamples);
  Padded := ((NSamples + 127) div 128) * 128;
  Total := Padded + csG4FrameLength div 2;
  SetLength(Wave, Total);
  SetLength(Valid, Total);
  for i := 0 to Total - 1 do
  begin
    Wave[i] := 0;
    Valid[i] := false;
  end;
  Offset := csG4FrameLength div 2;
  if PadLeft then Inc(Offset, Padded - NSamples);
  for i := 0 to NSamples - 1 do
  begin
    Wave[i + Offset] := Single(Samples.FData[i]);
    Valid[i + Offset] := true;
  end;
  // HF's floor division gives 0 frames here; Pascal's div would give 1
  if Total < csG4FrameLength + 1 then
    MMError('the audio clip is too short (at least 129 samples).');
  NumFrames := (Total - (csG4FrameLength + 1)) div csG4Hop + 1;
  // periodic Hann window (float32 as HF stores it)
  SetLength(Window, csG4FrameLength);
  for i := 0 to csG4FrameLength - 1 do
    Window[i] := Single(0.5 - 0.5 * Cos(2 * Pi * i / csG4FrameLength));
  // HTK mel filter bank, norm None
  SetLength(FilterFreqs, csG4Mels + 2);
  MelMin := HzToMelHTK(0);
  MelMax := HzToMelHTK(8000);
  for i := 0 to csG4Mels + 1 do
    FilterFreqs[i] := MelToHzHTK(MelMin + (MelMax - MelMin) * i /
      (csG4Mels + 1));
  SetLength(Bank, NumBins * csG4Mels);
  for K := 0 to NumBins - 1 do
  begin
    Fft := (csG4SampleRate / 2) * K / (NumBins - 1);
    for M := 0 to csG4Mels - 1 do
    begin
      Down := (Fft - FilterFreqs[M]) / (FilterFreqs[M + 1] - FilterFreqs[M]);
      Up := (FilterFreqs[M + 2] - Fft) / (FilterFreqs[M + 2] - FilterFreqs[M + 1]);
      Bank[K * csG4Mels + M] := Max(0, Min(Down, Up));
    end;
  end;
  SetLength(Frame, csG4FFT);
  SetLength(CosTab, csG4FFT);
  SetLength(SinTab, csG4FFT);
  SetLength(ScrRe, csG4FFT);
  SetLength(ScrIm, csG4FFT);
  SetLength(Power, NumBins);
  for i := 0 to csG4FFT - 1 do
  begin
    CosTab[i] := Cos(2 * Pi * i / csG4FFT);
    SinTab[i] := Sin(2 * Pi * i / csG4FFT);
  end;
  if not SplitTwoFactors(csG4FFT, N1, N2) then N1 := 0;
  Mel.ReSize(NumFrames, 1, csG4Mels);
  SetLength(Mask, NumFrames);
  for F := 0 to NumFrames - 1 do
  begin
    Start := F * csG4Hop;
    for i := 0 to csG4FFT - 1 do Frame[i] := 0;
    for i := 0 to csG4FrameLength - 1 do
      Frame[i] := Single(Single(Wave[Start + i]) * Single(Window[i]));
    RealFramePowerSpectrum(Frame, csG4FFT, NumBins, N1, N2, CosTab, SinTab,
      ScrRe, ScrIm, Power);
    for K := 0 to NumBins - 1 do Power[K] := Sqrt(Power[K]);
    Mask[F] := Valid[Start + csG4FrameLength];
    for M := 0 to csG4Mels - 1 do
    begin
      Acc := 0;
      for K := 0 to NumBins - 1 do
        Acc := Acc + Power[K] * Bank[K * csG4Mels + M];
      if Mask[F] then Mel.FData[F * csG4Mels + M] := Ln(Acc + 0.001)
      else Mel.FData[F * csG4Mels + M] := 0;
    end;
  end;
end;

function Gemma4AudioSoftTokenCount(const Mask: TNeuralBooleanArray): integer;
var
  i: integer;
begin
  // mask[::2][::2]: every 4th frame from 0
  Result := 0;
  i := 0;
  while i < Length(Mask) do
  begin
    if Mask[i] then Inc(Result);
    Inc(i, 4);
  end;
end;

// ---------------------------------------------------------- vision tower

constructor TGemma4VisionTower.Create(Reader: TNNetSafeTensorsReader;
  const Config: TGemma4MultimodalConfig; pThreaded: boolean);
var
  Tmp: TNNetVolume;
  L, Hd, D, KVW, QW, i, Quarter: integer;
  P: string;

  function Clip(const Name: string; OutF, InF: integer): TGemma4ClipLinear;
  begin
    Result := TGemma4ClipLinear.Create(FClipScratch);
    try
      Result.Load(Reader, P + Name + '.', OutF, InF, Tmp);
    except
      Result.Free;
      raise;
    end;
  end;

begin
  inherited Create();
  if not Config.HasVision then MMError('the config has no vision_config.');
  FConfig := Config.Vision;
  FTextHidden := Config.Text.HiddenSize;
  FOps := TNNetPlainOps.Create(pThreaded);
  FClipScratch := TNNetVolume.Create();
  Hd := FConfig.HiddenSize;
  D := FConfig.HeadDim;
  QW := FConfig.NumHeads * D;
  KVW := FConfig.NumKVHeads * D;
  Tmp := TNNetVolume.Create();
  try
    FInputProj := NewLinear(Reader,
      'vision_tower.patch_embedder.input_proj.weight', Hd,
      3 * FConfig.PatchSize * FConfig.PatchSize, Tmp);
    FPosTable := NewVec(Reader,
      'vision_tower.patch_embedder.position_embedding_table',
      2 * FConfig.PositionEmbeddingSize * Hd);
    if FConfig.Standardize then
    begin
      FStdBias := NewVec(Reader, 'vision_tower.std_bias', Hd);
      FStdScale := NewVec(Reader, 'vision_tower.std_scale', Hd);
    end;
    L := FConfig.NumLayers;
    SetLength(FInNorm, L); SetLength(FPostAttnNorm, L);
    SetLength(FPreFFNorm, L); SetLength(FPostFFNorm, L);
    SetLength(FQNorm, L); SetLength(FKNorm, L);
    SetLength(FQ, L); SetLength(FK, L); SetLength(FV, L); SetLength(FO, L);
    SetLength(FGate, L); SetLength(FUp, L); SetLength(FDown, L);
    for i := 0 to L - 1 do
    begin
      P := 'vision_tower.encoder.layers.' + IntToStr(i) + '.';
      FInNorm[i] := NewVec(Reader, P + 'input_layernorm.weight', Hd);
      FPostAttnNorm[i] := NewVec(Reader, P + 'post_attention_layernorm.weight', Hd);
      FPreFFNorm[i] := NewVec(Reader, P + 'pre_feedforward_layernorm.weight', Hd);
      FPostFFNorm[i] := NewVec(Reader, P + 'post_feedforward_layernorm.weight', Hd);
      FQNorm[i] := NewVec(Reader, P + 'self_attn.q_norm.weight', D);
      FKNorm[i] := NewVec(Reader, P + 'self_attn.k_norm.weight', D);
      FQ[i] := Clip('self_attn.q_proj', QW, Hd);
      FK[i] := Clip('self_attn.k_proj', KVW, Hd);
      FV[i] := Clip('self_attn.v_proj', KVW, Hd);
      FO[i] := Clip('self_attn.o_proj', Hd, QW);
      FGate[i] := Clip('mlp.gate_proj', FConfig.IntermediateSize, Hd);
      FUp[i] := Clip('mlp.up_proj', FConfig.IntermediateSize, Hd);
      FDown[i] := Clip('mlp.down_proj', Hd, FConfig.IntermediateSize);
    end;
    FEmbedProj := NewLinear(Reader, 'embed_vision.embedding_projection.weight',
      FTextHidden, Hd, Tmp);
  finally
    Tmp.Free;
  end;
  // inv_freq over spatial_dim = head_dim/2: theta^(-2c / (head_dim/2))
  Quarter := D div 4;
  SetLength(FInvFreq, Quarter);
  for i := 0 to Quarter - 1 do
    FInvFreq[i] := Power(FConfig.RopeTheta, -(2.0 * i) / (D div 2));
  FH := TNNetVolume.Create(); FT := TNNetVolume.Create();
  FQb := TNNetVolume.Create(); FKb := TNNetVolume.Create();
  FVb := TNNetVolume.Create(); FAttn := TNNetVolume.Create();
  FTmp := TNNetVolume.Create(); FG := TNNetVolume.Create();
  FU := TNNetVolume.Create();
  SetLength(FPackedK, FConfig.NumKVHeads);
  SetLength(FPackedVT, FConfig.NumKVHeads);
  for i := 0 to FConfig.NumKVHeads - 1 do
  begin
    FPackedK[i] := TNNetVolume.Create();
    FPackedVT[i] := TNNetVolume.Create();
  end;
end;

destructor TGemma4VisionTower.Destroy();

  procedure FreeVols(var A: array of TNNetVolume);
  var j: integer;
  begin
    for j := 0 to High(A) do A[j].Free;
  end;

  procedure FreeLins(var A: array of TGemma4ClipLinear);
  var j: integer;
  begin
    for j := 0 to High(A) do A[j].Free;
  end;

begin
  FreeVols(FInNorm); FreeVols(FPostAttnNorm); FreeVols(FPreFFNorm);
  FreeVols(FPostFFNorm); FreeVols(FQNorm); FreeVols(FKNorm);
  FreeLins(FQ); FreeLins(FK); FreeLins(FV); FreeLins(FO);
  FreeLins(FGate); FreeLins(FUp); FreeLins(FDown);
  FreeVols(FPackedK); FreeVols(FPackedVT); FreeVols(FScores);
  FInputProj.Free; FEmbedProj.Free;
  FPosTable.Free; FStdBias.Free; FStdScale.Free;
  FH.Free; FT.Free; FQb.Free; FKb.Free; FVb.Free; FAttn.Free; FTmp.Free;
  FG.Free; FU.Free;
  FClipScratch.Free;
  FOps.Free;
  inherited Destroy();
end;

procedure TGemma4VisionTower.ApplyRope(V: TNNetVolume;
  const RopeCos, RopeSin: array of double);
var
  N, Heads, D, Half, Quarter, T, H, Part, C, Base, Angle: integer;
  A, B, Cs, Sn: double;
begin
  D := FConfig.HeadDim;
  Heads := V.Depth div D;
  N := V.SizeX;
  Half := D div 2;
  Quarter := D div 4;
  for T := 0 to N - 1 do
    for H := 0 to Heads - 1 do
      for Part := 0 to 1 do
      begin
        Base := (T * Heads + H) * D + Part * Half;
        Angle := (T * 2 + Part) * Quarter;
        for C := 0 to Quarter - 1 do
        begin
          Cs := RopeCos[Angle + C]; Sn := RopeSin[Angle + C];
          A := V.FData[Base + C];
          B := V.FData[Base + C + Quarter];
          V.FData[Base + C] := A * Cs - B * Sn;
          V.FData[Base + C + Quarter] := B * Cs + A * Sn;
        end;
      end;
end;

const
  csG4QueryTile = 32;

procedure TGemma4VisionTower.AttentionJob(Index, ThreadNum: integer);
var
  Item, Items, H, KH, Tile, I0, Len, N, D, QW, i: integer;
  Sc: TNNetVolume;
  Row: TNeuralFloatArrPtr;
  MaxV, Sum: TNeuralFloat;
begin
  N := FJobN;
  D := FConfig.HeadDim;
  QW := FConfig.NumHeads * D;
  Sc := FScores[Index];
  Items := FConfig.NumHeads * FJobTiles;
  Item := Index;
  while Item < Items do
  begin
    H := Item div FJobTiles;
    Tile := Item mod FJobTiles;
    KH := H div (FConfig.NumHeads div FConfig.NumKVHeads);
    I0 := Tile * csG4QueryTile;
    Len := Min(csG4QueryTile, N - I0);
    // scores[b][a] = q_b . k_a
    TNNetVolume.DotProductsPacked(FPtr(Sc), N, FPtr(FPackedK[KH]), N,
      FPtr(FQb, I0 * QW + H * D), QW, Len, D, nil);
    for i := 0 to Len - 1 do
    begin
      Row := FPtr(Sc, i * N);
      MaxV := TNNetVolume.MaxValue(Row, N);
      Sum := TNNetVolume.ExpShiftSum(Row, Row, MaxV, N);
      TNNetVolume.Mul(Row, 1 / Sum, N);
    end;
    // out[b][dd] = p_b . vT_dd
    TNNetVolume.DotProductsPacked(FPtr(FAttn, I0 * QW + H * D), QW,
      FPtr(FPackedVT[KH]), D, FPtr(Sc), N, Len, N, nil);
    Inc(Item, ThreadNum);
  end;
end;

procedure TGemma4VisionTower.Attention();
var
  N, D, KVW, KH, j, dd, Threads, i: integer;
  Rows: TNNetVolume;
begin
  N := FQb.SizeX;
  D := FConfig.HeadDim;
  KVW := FConfig.NumKVHeads * D;
  FJobN := N;
  FJobTiles := (N + csG4QueryTile - 1) div csG4QueryTile;
  FAttn.ReSize(N, 1, FConfig.NumHeads * D);
  Rows := TNNetVolume.Create();
  try
    for KH := 0 to FConfig.NumKVHeads - 1 do
    begin
      Rows.ReSize(N * D, 1, 1);
      for j := 0 to N - 1 do
        for dd := 0 to D - 1 do
          Rows.FData[j * D + dd] := FKb.FData[j * KVW + KH * D + dd];
      FPackedK[KH].ReSize(TNNetVolume.PackedDotProductFloats(N, D), 1, 1);
      TNNetVolume.PackDotProductRows(FPtr(FPackedK[KH]), FPtr(Rows), N, D);
      for dd := 0 to D - 1 do
        for j := 0 to N - 1 do
          Rows.FData[dd * N + j] := FVb.FData[j * KVW + KH * D + dd];
      FPackedVT[KH].ReSize(TNNetVolume.PackedDotProductFloats(D, N), 1, 1);
      TNNetVolume.PackDotProductRows(FPtr(FPackedVT[KH]), FPtr(Rows), D, N);
    end;
  finally
    Rows.Free;
  end;
  if FOps.Threaded then Threads := fNTL.Count else Threads := 1;
  if Length(FScores) < Threads then
  begin
    i := Length(FScores);
    SetLength(FScores, Threads);
    for i := i to Threads - 1 do FScores[i] := TNNetVolume.Create();
  end;
  for i := 0 to Threads - 1 do FScores[i].ReSize(csG4QueryTile * N, 1, 1);
  if Threads > 1 then fNTL.StartProc(@AttentionJob)
  else AttentionJob(0, 1);
end;

procedure TGemma4VisionTower.Encode(Patches: TNNetVolume;
  const PosX, PosY: array of integer; SoftTokens: TNNetVolume);
var
  N, Hd, L, i, c, k, MaxX, MaxY, OutW, OutN, Bin, D, Quarter, Part, Pos: integer;
  Pooled: TNNetVolume;
  RopeCos, RopeSin: array of double;
  Ang: double;
begin
  N := Patches.SizeX;
  Hd := FConfig.HiddenSize;
  D := FConfig.HeadDim;
  if (Length(PosX) <> N) or (Length(PosY) <> N) then
    MMError('vision positions do not match the patches.');
  // patch embedder
  FTmp.Copy(Patches);
  for i := 0 to FTmp.Size - 1 do FTmp.FData[i] := 2 * (FTmp.FData[i] - 0.5);
  FOps.PointwiseConv(FTmp, FH, FInputProj);
  for i := 0 to N - 1 do
  begin
    if (PosX[i] < 0) or (PosY[i] < 0) or
       (PosX[i] >= FConfig.PositionEmbeddingSize) or
       (PosY[i] >= FConfig.PositionEmbeddingSize) then
      MMError('patch position outside 0..position_embedding_size-1.');
    for c := 0 to Hd - 1 do
      FH.FData[i * Hd + c] := FH.FData[i * Hd + c] +
        FPosTable.FData[PosX[i] * Hd + c] +
        FPosTable.FData[(FConfig.PositionEmbeddingSize + PosY[i]) * Hd + c];
  end;
  // 2-D RoPE angles once per image, shared by every layer and head
  Quarter := D div 4;
  SetLength(RopeCos, N * 2 * Quarter);
  SetLength(RopeSin, N * 2 * Quarter);
  for i := 0 to N - 1 do
    for Part := 0 to 1 do
    begin
      if Part = 0 then Pos := PosX[i] else Pos := PosY[i];
      for c := 0 to Quarter - 1 do
      begin
        Ang := Pos * double(FInvFreq[c]);
        RopeCos[(i * 2 + Part) * Quarter + c] := Cos(Ang);
        RopeSin[(i * 2 + Part) * Quarter + c] := Sin(Ang);
      end;
    end;
  for L := 0 to FConfig.NumLayers - 1 do
  begin
    FT.Copy(FH);
    RMSNormRows(FT, Hd, FConfig.RmsNormEps, FInNorm[L]);
    FQ[L].Run(FOps, FT, FQb);
    RMSNormRows(FQb, D, FConfig.RmsNormEps, FQNorm[L]);
    ApplyRope(FQb, RopeCos, RopeSin);
    FK[L].Run(FOps, FT, FKb);
    RMSNormRows(FKb, D, FConfig.RmsNormEps, FKNorm[L]);
    ApplyRope(FKb, RopeCos, RopeSin);
    FV[L].Run(FOps, FT, FVb);
    RMSNormRows(FVb, D, FConfig.RmsNormEps, nil);
    Attention();
    FO[L].Run(FOps, FAttn, FT);
    RMSNormRows(FT, Hd, FConfig.RmsNormEps, FPostAttnNorm[L]);
    FH.Add(FT);
    FT.Copy(FH);
    RMSNormRows(FT, Hd, FConfig.RmsNormEps, FPreFFNorm[L]);
    FGate[L].Run(FOps, FT, FG);
    FUp[L].Run(FOps, FT, FU);
    GeluTanhMul(FG, FU, FT);
    FDown[L].Run(FOps, FG, FT);
    RMSNormRows(FT, Hd, FConfig.RmsNormEps, FPostFFNorm[L]);
    FH.Add(FT);
  end;
  // pooler: k x k average by position, * sqrt(hidden)
  k := FConfig.PoolingKernelSize;
  MaxX := 0; MaxY := 0;
  for i := 0 to N - 1 do
  begin
    if PosX[i] > MaxX then MaxX := PosX[i];
    if PosY[i] > MaxY then MaxY := PosY[i];
  end;
  OutW := (MaxX + 1) div k;
  OutN := OutW * ((MaxY + 1) div k);
  if OutN * k * k <> N then
    MMError('the patch grid is not a whole number of pooling windows.');
  Pooled := TNNetVolume.Create(OutN, 1, Hd);
  try
    Pooled.Fill(0);
    for i := 0 to N - 1 do
    begin
      Bin := (PosX[i] div k) + OutW * (PosY[i] div k);
      for c := 0 to Hd - 1 do
        Pooled.FData[Bin * Hd + c] := Pooled.FData[Bin * Hd + c] +
          FH.FData[i * Hd + c];
    end;
    // HF averages (/k^2) then scales by sqrt(hidden) in float32
    for i := 0 to Pooled.Size - 1 do
      Pooled.FData[i] := (Pooled.FData[i] / (k * k)) * Sqrt(Hd);
    if FConfig.Standardize then
      for i := 0 to OutN - 1 do
        for c := 0 to Hd - 1 do
          Pooled.FData[i * Hd + c] := (Pooled.FData[i * Hd + c] -
            FStdBias.FData[c]) * FStdScale.FData[c];
    RMSNormRows(Pooled, Hd, FConfig.RmsNormEps, nil);
    FOps.PointwiseConv(Pooled, SoftTokens, FEmbedProj);
  finally
    Pooled.Free;
  end;
end;

// ----------------------------------------------------------- audio tower

constructor TGemma4AudioTower.Create(Reader: TNNetSafeTensorsReader;
  const Config: TGemma4MultimodalConfig; pThreaded: boolean);
var
  Tmp, PE: TNNetVolume;
  RelW: TNNetPlainConvWeights;
  L, Hd, i, NumT, P, Ctx: integer;
  Pre: string;
  LogInc: double;

  function Clip(const Name: string; OutF, InF: integer): TGemma4ClipLinear;
  begin
    Result := TGemma4ClipLinear.Create(FClipScratch);
    try
      Result.Load(Reader, Pre + Name + '.', OutF, InF, Tmp);
    except
      Result.Free;
      raise;
    end;
  end;

  // torch Conv2d [Cout][Cin][3][3] -> packed rows [Cout][kh][kw][Cin]
  function PackConv(const Name: string; Cout, Cin: integer): TNNetVolume;
  var
    Rows: TNNetVolume;
    o, c, kh, kw: integer;
  begin
    LoadVec(Reader, Name, Tmp, Cout * Cin * 9);
    Rows := TNNetVolume.Create(Cout * Cin * 9, 1, 1);
    try
      for o := 0 to Cout - 1 do
        for c := 0 to Cin - 1 do
          for kh := 0 to 2 do
            for kw := 0 to 2 do
              Rows.FData[o * 9 * Cin + (kh * 3 + kw) * Cin + c] :=
                Tmp.FData[((o * Cin + c) * 3 + kh) * 3 + kw];
      Result := TNNetVolume.Create(
        TNNetVolume.PackedDotProductFloats(Cout, 9 * Cin), 1, 1);
      TNNetVolume.PackDotProductRows(FPtr(Result), FPtr(Rows), Cout, 9 * Cin);
    finally
      Rows.Free;
    end;
  end;

begin
  inherited Create();
  if not Config.HasAudio then MMError('the config has no audio_config.');
  FConfig := Config.Audio;
  FTextHidden := Config.Text.HiddenSize;
  FOps := TNNetPlainOps.Create(pThreaded);
  FClipScratch := TNNetVolume.Create();
  Hd := FConfig.HiddenSize;
  Tmp := TNNetVolume.Create();
  PE := TNNetVolume.Create();
  try
    Pre := 'audio_tower.subsample_conv_projection.';
    FConv0 := PackConv(Pre + 'layer0.conv.weight', FConfig.SubsampleChannels0, 1);
    FConv1 := PackConv(Pre + 'layer1.conv.weight', FConfig.SubsampleChannels1,
      FConfig.SubsampleChannels0);
    FNorm0 := NewVec(Reader, Pre + 'layer0.norm.weight', FConfig.SubsampleChannels0);
    FNorm1 := NewVec(Reader, Pre + 'layer1.norm.weight', FConfig.SubsampleChannels1);
    FInputProj := NewLinear(Reader, Pre + 'input_proj_linear.weight', Hd,
      (FConfig.SubsampleChannels0 div 4) * FConfig.SubsampleChannels1, Tmp);
    FOutputProj := NewLinear(Reader, 'audio_tower.output_proj.weight',
      FConfig.OutputProjDims, Hd, Tmp, 'audio_tower.output_proj.bias');
    FEmbedProj := NewLinear(Reader, 'embed_audio.embedding_projection.weight',
      FTextHidden, FConfig.OutputProjDims, Tmp);
    // sinusoidal relative positions C//2 .. 0, [sin | cos]
    Ctx := FConfig.ChunkSize + FConfig.ContextLeft - 1 + FConfig.ContextRight;
    P := Ctx div 2 + 1;
    NumT := Hd div 2;
    LogInc := Ln(10000.0) / Max(NumT - 1, 1);
    PE.ReSize(P, 1, Hd);
    for i := 0 to P - 1 do
      for L := 0 to NumT - 1 do
      begin
        PE.FData[i * Hd + L] := Sin((Ctx div 2 - i) * Exp(-L * LogInc));
        PE.FData[i * Hd + NumT + L] := Cos((Ctx div 2 - i) * Exp(-L * LogInc));
      end;
    L := FConfig.NumLayers;
    SetLength(FFF1Pre, L); SetLength(FFF1Post, L); SetLength(FFF2Pre, L);
    SetLength(FFF2Post, L); SetLength(FPreAttn, L); SetLength(FPostAttn, L);
    SetLength(FNormOut, L); SetLength(FConvPre, L); SetLength(FConvNorm, L);
    SetLength(FPerDimScale, L); SetLength(FDepthwise, L); SetLength(FRelK, L);
    SetLength(FFF1a, L); SetLength(FFF1b, L); SetLength(FFF2a, L);
    SetLength(FFF2b, L); SetLength(FQ, L); SetLength(FK, L); SetLength(FV, L);
    SetLength(FPost, L); SetLength(FLinStart, L); SetLength(FLinEnd, L);
    for i := 0 to L - 1 do
    begin
      Pre := 'audio_tower.layers.' + IntToStr(i) + '.';
      FFF1Pre[i] := NewVec(Reader, Pre + 'feed_forward1.pre_layer_norm.weight', Hd);
      FFF1Post[i] := NewVec(Reader, Pre + 'feed_forward1.post_layer_norm.weight', Hd);
      FFF2Pre[i] := NewVec(Reader, Pre + 'feed_forward2.pre_layer_norm.weight', Hd);
      FFF2Post[i] := NewVec(Reader, Pre + 'feed_forward2.post_layer_norm.weight', Hd);
      FPreAttn[i] := NewVec(Reader, Pre + 'norm_pre_attn.weight', Hd);
      FPostAttn[i] := NewVec(Reader, Pre + 'norm_post_attn.weight', Hd);
      FNormOut[i] := NewVec(Reader, Pre + 'norm_out.weight', Hd);
      FConvPre[i] := NewVec(Reader, Pre + 'lconv1d.pre_layer_norm.weight', Hd);
      FConvNorm[i] := NewVec(Reader, Pre + 'lconv1d.conv_norm.weight', Hd);
      FPerDimScale[i] := NewVec(Reader, Pre + 'self_attn.per_dim_scale',
        Hd div FConfig.NumHeads);
      FDepthwise[i] := NewVec(Reader, Pre + 'lconv1d.depthwise_conv1d.weight',
        Hd * FConfig.ConvKernelSize);
      FFF1a[i] := Clip('feed_forward1.ffw_layer_1', 4 * Hd, Hd);
      FFF1b[i] := Clip('feed_forward1.ffw_layer_2', Hd, 4 * Hd);
      FFF2a[i] := Clip('feed_forward2.ffw_layer_1', 4 * Hd, Hd);
      FFF2b[i] := Clip('feed_forward2.ffw_layer_2', Hd, 4 * Hd);
      FQ[i] := Clip('self_attn.q_proj', Hd, Hd);
      FK[i] := Clip('self_attn.k_proj', Hd, Hd);
      FV[i] := Clip('self_attn.v_proj', Hd, Hd);
      FPost[i] := Clip('self_attn.post', Hd, Hd);
      FLinStart[i] := Clip('lconv1d.linear_start', 2 * Hd, Hd);
      FLinEnd[i] := Clip('lconv1d.linear_end', Hd, Hd);
      RelW := NewLinear(Reader, Pre + 'self_attn.relative_k_proj.weight',
        Hd, Hd, Tmp);
      try
        FRelK[i] := TNNetVolume.Create();
        FOps.PointwiseConv(PE, FRelK[i], RelW);
      finally
        RelW.Free;
      end;
    end;
  finally
    PE.Free;
    Tmp.Free;
  end;
  FX := TNNetVolume.Create(); FT := TNNetVolume.Create();
  FT2 := TNNetVolume.Create(); FQb := TNNetVolume.Create();
  FKb := TNNetVolume.Create(); FVb := TNNetVolume.Create();
  FAttn := TNNetVolume.Create(); FTmp := TNNetVolume.Create();
end;

destructor TGemma4AudioTower.Destroy();

  procedure FreeVols(var A: array of TNNetVolume);
  var j: integer;
  begin
    for j := 0 to High(A) do A[j].Free;
  end;

  procedure FreeLins(var A: array of TGemma4ClipLinear);
  var j: integer;
  begin
    for j := 0 to High(A) do A[j].Free;
  end;

begin
  FreeVols(FFF1Pre); FreeVols(FFF1Post); FreeVols(FFF2Pre); FreeVols(FFF2Post);
  FreeVols(FPreAttn); FreeVols(FPostAttn); FreeVols(FNormOut);
  FreeVols(FConvPre); FreeVols(FConvNorm); FreeVols(FPerDimScale);
  FreeVols(FDepthwise); FreeVols(FRelK); FreeVols(FPatch);
  FreeLins(FFF1a); FreeLins(FFF1b); FreeLins(FFF2a); FreeLins(FFF2b);
  FreeLins(FQ); FreeLins(FK); FreeLins(FV); FreeLins(FPost);
  FreeLins(FLinStart); FreeLins(FLinEnd);
  FConv0.Free; FConv1.Free; FNorm0.Free; FNorm1.Free;
  FInputProj.Free; FOutputProj.Free; FEmbedProj.Free;
  FX.Free; FT.Free; FT2.Free; FQb.Free; FKb.Free; FVb.Free; FAttn.Free;
  FTmp.Free;
  FClipScratch.Free;
  FOps.Free;
  inherited Destroy();
end;

procedure TGemma4AudioTower.ConvJob(Index, ThreadNum: integer);
var
  TStart, TFinish, T2, F2, Kh, Kw, T, F, PatchLen, Base: integer;
  Patch: TNNetVolume;
begin
  TNeuralThreadList.CalculateWorkingRange(Index, ThreadNum, FJobTOut,
    TStart, TFinish);
  if TStart > TFinish then exit;
  PatchLen := 9 * FJobCin;
  Patch := FPatch[Index];
  for T2 := TStart to TFinish do
  begin
    for F2 := 0 to FJobFOut - 1 do
      for Kh := 0 to 2 do
        for Kw := 0 to 2 do
        begin
          T := 2 * T2 - 1 + Kh;
          F := 2 * F2 - 1 + Kw;
          Base := F2 * PatchLen + (Kh * 3 + Kw) * FJobCin;
          if (T < 0) or (T >= FJobTIn) or (F < 0) or (F >= FJobFIn) then
            FillChar(Patch.FData[Base], FJobCin * SizeOf(TNeuralFloat), 0)
          else
            Move(FJobIn.FData[(T * FJobFIn + F) * FJobCin], Patch.FData[Base],
              FJobCin * SizeOf(TNeuralFloat));
        end;
    TNNetVolume.DotProductsPacked(FPtr(FJobOut, T2 * FJobFOut * FJobCout),
      FJobCout, FPtr(FJobW), FJobCout, FPtr(Patch), PatchLen, FJobFOut,
      PatchLen, nil);
  end;
end;

procedure TGemma4AudioTower.Conv2DStride2(Input, Output, PackedW: TNNetVolume;
  TIn, FIn, Cin, Cout: integer; out TOut, FOut: integer);
var
  Threads, i: integer;
begin
  TOut := (TIn + 1) div 2;
  FOut := (FIn + 1) div 2;
  Output.ReSize(TOut * FOut * Cout, 1, 1);
  FJobIn := Input; FJobOut := Output; FJobW := PackedW;
  FJobTIn := TIn; FJobFIn := FIn; FJobCin := Cin;
  FJobTOut := TOut; FJobFOut := FOut; FJobCout := Cout;
  if FOps.Threaded and (TOut > 1) then Threads := fNTL.Count else Threads := 1;
  if Length(FPatch) < Threads then
  begin
    i := Length(FPatch);
    SetLength(FPatch, Threads);
    for i := i to Threads - 1 do FPatch[i] := TNNetVolume.Create();
  end;
  for i := 0 to Threads - 1 do FPatch[i].ReSize(FOut * 9 * Cin, 1, 1);
  if Threads > 1 then fNTL.StartProc(@ConvJob) else ConvJob(0, 1);
end;

// LayerNorm (no bias) over the channels of each position, then ReLU.
procedure LayerNormReLU(V: TNNetVolume; Channels: integer; Eps: double;
  Gain: TNNetVolume);
var
  P, c, Base: integer;
  Mean, Variance, Inv, X: double;
begin
  for P := 0 to V.Size div Channels - 1 do
  begin
    Base := P * Channels;
    Mean := 0;
    for c := 0 to Channels - 1 do Mean := Mean + V.FData[Base + c];
    Mean := Mean / Channels;
    Variance := 0;
    for c := 0 to Channels - 1 do
      Variance := Variance + Sqr(V.FData[Base + c] - Mean);
    Inv := 1 / Sqrt(Variance / Channels + Eps);
    for c := 0 to Channels - 1 do
    begin
      X := (V.FData[Base + c] - Mean) * Inv * Gain.FData[c];
      if X < 0 then X := 0;
      V.FData[Base + c] := X;
    end;
  end;
end;

procedure TGemma4AudioTower.FeedForward(L: integer; FirstHalf: boolean);
var
  Pre, Post: TNNetVolume;
  A, B: TGemma4ClipLinear;
  G: TNeuralFloat;
begin
  if FirstHalf then
  begin
    Pre := FFF1Pre[L]; Post := FFF1Post[L]; A := FFF1a[L]; B := FFF1b[L];
  end
  else
  begin
    Pre := FFF2Pre[L]; Post := FFF2Post[L]; A := FFF2a[L]; B := FFF2b[L];
  end;
  G := FConfig.GradientClipping;
  FT.Copy(FX);
  TNNetVolume.ClampAbs(FPtr(FT), G, FT.Size);
  RMSNormRows(FT, FConfig.HiddenSize, FConfig.RmsNormEps, Pre);
  A.Run(FOps, FT, FT2);
  SiLUInPlace(FT2, FT);
  B.Run(FOps, FT2, FT);
  TNNetVolume.ClampAbs(FPtr(FT), G, FT.Size);
  RMSNormRows(FT, FConfig.HiddenSize, FConfig.RmsNormEps, Post);
  FX.MulAdd(FConfig.ResidualWeight, FT);
end;

procedure TGemma4AudioTower.SelfAttention(L: integer;
  const Valid: TNeuralBooleanArray);
var
  N, Hd, Heads, D, H, i, j, dd, Dist, P, PCount, Left, Right, Ctx: integer;
  QScale: array of double;
  KScale, S, MaxV, Sum, Cap: double;
  Scores: array of double;
  Keys: array of integer;
  NK, kk: integer;
  QBase, KBase: integer;
begin
  N := FX.SizeX;
  Hd := FConfig.HiddenSize;
  Heads := FConfig.NumHeads;
  D := Hd div Heads;
  Left := FConfig.ContextLeft - 1;
  Right := FConfig.ContextRight;
  Ctx := FConfig.ChunkSize + Left + Right;
  PCount := Ctx div 2 + 1;
  Cap := FConfig.LogitCap;
  FQ[L].Run(FOps, FT, FQb);
  FK[L].Run(FOps, FT, FKb);
  FV[L].Run(FOps, FT, FVb);
  SetLength(QScale, D);
  for dd := 0 to D - 1 do
    QScale[dd] := (1 / Sqrt(D)) / Ln(2) *
      SoftPlus(FPerDimScale[L].FData[dd]);
  KScale := Ln(1 + Exp(1)) / Ln(2);
  for i := 0 to N - 1 do
    for H := 0 to Heads - 1 do
      for dd := 0 to D - 1 do
      begin
        FQb.FData[i * Hd + H * D + dd] :=
          FQb.FData[i * Hd + H * D + dd] * QScale[dd];
        FKb.FData[i * Hd + H * D + dd] :=
          FKb.FData[i * Hd + H * D + dd] * KScale;
      end;
  FAttn.ReSize(N, 1, Hd);
  FAttn.Fill(0);
  SetLength(Scores, Left + Right + 1);
  SetLength(Keys, Left + Right + 1);
  for i := 0 to N - 1 do
  begin
    NK := 0;
    for j := i - Left + 1 to i + Max(Right - 1, 0) do
      if (j >= 0) and (j < N) and Valid[j] then
      begin
        Keys[NK] := j;
        Inc(NK);
      end;
    if NK = 0 then continue;
    for H := 0 to Heads - 1 do
    begin
      QBase := i * Hd + H * D;
      MaxV := -MaxDouble;
      for kk := 0 to NK - 1 do
      begin
        j := Keys[kk];
        KBase := j * Hd + H * D;
        S := 0;
        for dd := 0 to D - 1 do
          S := S + double(FQb.FData[QBase + dd]) * FKb.FData[KBase + dd];
        Dist := i - j;
        P := Left - Dist;
        if (P >= 0) and (P < PCount) then
          for dd := 0 to D - 1 do
            S := S + double(FQb.FData[QBase + dd]) *
              FRelK[L].FData[P * Hd + H * D + dd];
        S := Cap * Tanh(S / Cap);
        Scores[kk] := S;
        if S > MaxV then MaxV := S;
      end;
      Sum := 0;
      for kk := 0 to NK - 1 do
      begin
        Scores[kk] := Exp(Scores[kk] - MaxV);
        Sum := Sum + Scores[kk];
      end;
      for kk := 0 to NK - 1 do
      begin
        j := Keys[kk];
        S := Scores[kk] / Sum;
        for dd := 0 to D - 1 do
          FAttn.FData[QBase + dd] := FAttn.FData[QBase + dd] +
            S * FVb.FData[j * Hd + H * D + dd];
      end;
    end;
  end;
  FPost[L].Run(FOps, FAttn, FT);
end;

procedure TGemma4AudioTower.LightConv(L: integer);
var
  N, Hd, K, t, c, kk, Src: integer;
  Acc: double;
  G: TNeuralFloat;
begin
  N := FX.SizeX;
  Hd := FConfig.HiddenSize;
  K := FConfig.ConvKernelSize;
  G := FConfig.GradientClipping;
  FT.Copy(FX);
  RMSNormRows(FT, Hd, FConfig.RmsNormEps, FConvPre[L]);
  FLinStart[L].Run(FOps, FT, FT2);
  // GLU: first half * sigmoid(second half)
  FT.ReSize(N, 1, Hd);
  for t := 0 to N - 1 do
  begin
    TNNetVolume.Sigmoid(FPtr(FT, t * Hd), FPtr(FT2, t * 2 * Hd + Hd), Hd);
    TNNetVolume.Mul(FPtr(FT, t * Hd), FPtr(FT2, t * 2 * Hd), Hd);
  end;
  // causal depthwise conv, left pad K-1
  FTmp.ReSize(N, 1, Hd);
  for t := 0 to N - 1 do
    for c := 0 to Hd - 1 do
    begin
      Acc := 0;
      for kk := 0 to K - 1 do
      begin
        Src := t - (K - 1) + kk;
        if Src >= 0 then
          Acc := Acc + FDepthwise[L].FData[c * K + kk] * FT.FData[Src * Hd + c];
      end;
      FTmp.FData[t * Hd + c] := Acc;
    end;
  TNNetVolume.ClampAbs(FPtr(FTmp), G, FTmp.Size);
  RMSNormRows(FTmp, Hd, FConfig.RmsNormEps, FConvNorm[L]);
  SiLUInPlace(FTmp, FT2);
  FLinEnd[L].Run(FOps, FTmp, FT);
  FX.Add(FT);
end;

procedure TGemma4AudioTower.Encode(Mel: TNNetVolume;
  const Mask: TNeuralBooleanArray; SoftTokens: TNNetVolume);
var
  T0, F0, T1, F1, T2, F2, i, c, L, Hd, NValid, Row: integer;
  Valid1, Valid2: TNeuralBooleanArray;
  A, B, Valid: TNNetVolume;
  G: TNeuralFloat;
begin
  T0 := Mel.SizeX;
  F0 := Mel.Depth;
  Hd := FConfig.HiddenSize;
  G := FConfig.GradientClipping;
  if Length(Mask) <> T0 then MMError('the mel mask length differs.');
  if F0 <> FConfig.SubsampleChannels0 then
    MMError('the mel bins must equal subsampling_conv_channels[0].');
  A := TNNetVolume.Create();
  B := TNNetVolume.Create();
  try
    A.Copy(Mel);
    for i := 0 to T0 - 1 do
      if not Mask[i] then
        for c := 0 to F0 - 1 do A.FData[i * F0 + c] := 0;
    Conv2DStride2(A, B, FConv0, T0, F0, 1, FConfig.SubsampleChannels0, T1, F1);
    LayerNormReLU(B, FConfig.SubsampleChannels0, FConfig.RmsNormEps, FNorm0);
    SetLength(Valid1, T1);
    for i := 0 to T1 - 1 do Valid1[i] := Mask[2 * i];
    for i := 0 to T1 - 1 do
      if not Valid1[i] then
        FillChar(B.FData[i * F1 * FConfig.SubsampleChannels0],
          F1 * FConfig.SubsampleChannels0 * SizeOf(TNeuralFloat), 0);
    Conv2DStride2(B, A, FConv1, T1, F1, FConfig.SubsampleChannels0,
      FConfig.SubsampleChannels1, T2, F2);
    LayerNormReLU(A, FConfig.SubsampleChannels1, FConfig.RmsNormEps, FNorm1);
    SetLength(Valid2, T2);
    for i := 0 to T2 - 1 do Valid2[i] := Valid1[2 * i];
    A.ReSize(T2, 1, F2 * FConfig.SubsampleChannels1);
    FOps.PointwiseConv(A, FX, FInputProj);
  finally
    A.Free;
    B.Free;
  end;
  for L := 0 to FConfig.NumLayers - 1 do
  begin
    FeedForward(L, true);
    // attention block
    FT.Copy(FX);
    TNNetVolume.ClampAbs(FPtr(FT), G, FT.Size);
    RMSNormRows(FT, Hd, FConfig.RmsNormEps, FPreAttn[L]);
    SelfAttention(L, Valid2);
    TNNetVolume.ClampAbs(FPtr(FT), G, FT.Size);
    RMSNormRows(FT, Hd, FConfig.RmsNormEps, FPostAttn[L]);
    FX.Add(FT);
    LightConv(L);
    FeedForward(L, false);
    TNNetVolume.ClampAbs(FPtr(FX), G, FX.Size);
    RMSNormRows(FX, Hd, FConfig.RmsNormEps, FNormOut[L]);
  end;
  FOps.PointwiseConv(FX, FT, FOutputProj);
  NValid := 0;
  for i := 0 to T2 - 1 do if Valid2[i] then Inc(NValid);
  Valid := TNNetVolume.Create(Max(NValid, 1), 1, FConfig.OutputProjDims);
  try
    Row := 0;
    for i := 0 to T2 - 1 do
      if Valid2[i] then
      begin
        Move(FT.FData[i * FConfig.OutputProjDims],
          Valid.FData[Row * FConfig.OutputProjDims],
          FConfig.OutputProjDims * SizeOf(TNeuralFloat));
        Inc(Row);
      end;
    if NValid = 0 then
    begin
      SoftTokens.ReSize(0, 1, FTextHidden);
      exit;
    end;
    RMSNormRows(Valid, FConfig.OutputProjDims, FConfig.RmsNormEps, nil);
    FOps.PointwiseConv(Valid, SoftTokens, FEmbedProj);
  finally
    Valid.Free;
  end;
end;

// ------------------------------------------------------------ injection

function Gemma4IsPlaceholder(const Config: TGemma4MultimodalConfig;
  Id: integer): boolean;
begin
  Result := (Id = Config.ImageTokenId) or (Id = Config.AudioTokenId) or
    (Id = Config.VideoTokenId);
end;

function Gemma4ArmSoftTokens(Embedding: TNNetEmbedding;
  const TokenIds: array of integer; FirstPos, Count: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer): integer;
var
  t, Id, Hd, ICur, ACur, N: integer;
  Rows: array of integer;
  Srcs: array of TNeuralFloatArrPtr;

  function Take(Src: TNNetVolume; var Cur: integer): TNeuralFloatArrPtr;
  begin
    if (Src = nil) or (Cur >= Src.SizeX) then
      MMError('more placeholders in the prompt than soft tokens.');
    if Src.SizeY <> 1 then MMError('soft tokens must be (N,1,hidden).');
    if Src.Depth <> Hd then
      MMError('soft tokens have depth ' + IntToStr(Src.Depth) +
        ', the text hidden size is ' + IntToStr(Hd) + '.');
    Result := TNeuralFloatArrPtr(@Src.FData[Cur * Hd]);
    Inc(Cur);
  end;

begin
  if (FirstPos < 0) or (Count < 0) or (FirstPos + Count > Length(TokenIds)) then
    MMError('window out of range.');
  // the override copies EmbeddingSize floats per row: check against the layer
  Hd := Embedding.EmbeddingSize;
  ICur := ImageCursor;
  ACur := AudioCursor;
  SetLength(Rows, Count);
  SetLength(Srcs, Count);
  N := 0;
  for t := 0 to Count - 1 do
  begin
    Id := TokenIds[FirstPos + t];
    if Id = Config.ImageTokenId then Srcs[N] := Take(ImageTokens, ICur)
    else if Id = Config.AudioTokenId then Srcs[N] := Take(AudioTokens, ACur)
    else if Id = Config.VideoTokenId then
      MMError('video placeholders are not supported yet.')
    else continue;
    Rows[N] := t;
    Inc(N);
  end;
  if N > 0 then
  begin
    SetLength(Rows, N);
    SetLength(Srcs, N);
    Embedding.OverrideNextRows(Rows, Srcs);
  end;
  ImageCursor := ICur;
  AudioCursor := ACur;
  Result := N;
end;

procedure Gemma4ConcatSoftTokens(const Parts: array of TNNetVolume;
  Dest: TNNetVolume);
var
  i, Rows, Hd, At: integer;
begin
  Rows := 0;
  Hd := -1;
  for i := 0 to High(Parts) do
  begin
    if Parts[i] = nil then MMError('nil soft-token part.');
    if Parts[i] = Dest then MMError('Dest cannot be one of the parts.');
    if Parts[i].SizeY <> 1 then MMError('soft tokens must be (N,1,hidden).');
    if Hd < 0 then Hd := Parts[i].Depth
    else if Parts[i].Depth <> Hd then
      MMError('soft-token parts differ in hidden size.');
    Inc(Rows, Parts[i].SizeX);
  end;
  if Hd < 0 then MMError('no soft-token parts.');
  Dest.ReSize(Rows, 1, Hd);
  At := 0;
  for i := 0 to High(Parts) do
    if Parts[i].Size > 0 then
    begin
      Move(Parts[i].FData[0], Dest.FData[At],
        Parts[i].Size * SizeOf(TNeuralFloat));
      Inc(At, Parts[i].Size);
    end;
end;

function Gemma4TextEmbedding(Net: TNNet): TNNetEmbedding;
begin
  if (Net.Layers.Count <= 2) or not (Net.Layers[1] is TNNetEmbedding) then
    MMError('the net is not a Gemma 4 decoder (layer 1 must be the token ' +
      'embedding).');
  Result := TNNetEmbedding(Net.Layers[1]);
end;

// Gemma4StreamStep on a window volume InV of the net's width: fills it from
// TokenIds[FirstPos..], arms the soft tokens, steps.
procedure Gemma4StepWindow(Session: TNNetStreamingDecoder; InV: TNNetVolume;
  const TokenIds: array of integer; FirstPos: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer; ToHidden: boolean);
var
  Emb: TNNetEmbedding;
  i, Count: integer;
begin
  Emb := Gemma4TextEmbedding(Session.Net);
  Count := InV.SizeX;
  for i := 0 to Count - 1 do
    if Gemma4IsPlaceholder(Config, TokenIds[FirstPos + i]) then
      InV.FData[i] := Config.Text.PadTokenId
    else InV.FData[i] := TokenIds[FirstPos + i];
  Emb.ClearRowOverrides();
  Gemma4ArmSoftTokens(Emb, TokenIds, FirstPos, Count, Config, ImageTokens,
    AudioTokens, ImageCursor, AudioCursor);
  try
    if ToHidden then Session.StepForwardToHidden(InV, FirstPos)
    else Session.StepForward(InV, FirstPos);
  finally
    Emb.ClearRowOverrides();   // consumed by the forward; dropped on error
  end;
end;

procedure Gemma4StreamStep(Session: TNNetStreamingDecoder;
  const TokenIds: array of integer; FirstPos, Count: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer; ToHidden: boolean);
var
  InV: TNNetVolume;
  W: integer;
begin
  W := Session.Net.Layers[0].Output.SizeX;
  // a short window would leave pad rows in the KV cache
  if (Count <> W) or (FirstPos < 0) or
     (FirstPos + Count > Length(TokenIds)) then
    MMError('window out of range (Count must equal the net width ' +
      IntToStr(W) + ').');
  InV := TNNetVolume.Create(W, 1, 1);
  try
    Gemma4StepWindow(Session, InV, TokenIds, FirstPos, Config, ImageTokens,
      AudioTokens, ImageCursor, AudioCursor, ToHidden);
  finally
    InV.Free;
  end;
end;

function Gemma4StreamPrefill(const Sessions: array of TNNetStreamingDecoder;
  const TokenIds: array of integer; FirstPos: integer;
  const Config: TGemma4MultimodalConfig; ImageTokens, AudioTokens: TNNetVolume;
  var ImageCursor, AudioCursor: integer;
  Snap: TNNetDecoderSessionSnapshot): integer;
var
  LastSession, SessionPos, Width, TokenCount: integer;
  EntryImageCursor, EntryAudioCursor: integer;
  OwnSnap: TNNetDecoderSessionSnapshot;
  ActiveSession: TNNetStreamingDecoder;
  Windows: array of TNNetVolume;
  WindowsFed: array of integer;

  procedure StepWindow(Session: TNNetStreamingDecoder; Window: TNNetVolume;
    WindowFirstPos: integer);
  begin
    Gemma4StepWindow(Session, Window, TokenIds, WindowFirstPos, Config,
      ImageTokens, AudioTokens, ImageCursor, AudioCursor, {ToHidden=}true);
  end;

begin
  Result := 0;
  LastSession := High(Sessions);
  TokenCount := Length(TokenIds);
  if LastSession < 0 then MMError('no sessions to prefill with.');
  if Sessions[LastSession].Net.Layers[0].Output.SizeX <> 1 then
    MMError('the last prefill session must be the SeqLen-1 decode session.');
  if (FirstPos < 0) or (FirstPos >= TokenCount) then
    MMError('nothing to prefill from position ' + IntToStr(FirstPos) + '.');
  // the fused attention only prints on a cache overflow, then reads past it
  for SessionPos := 0 to LastSession do
    if Sessions[SessionPos].MaxCacheLen() < TokenCount then
      MMError('prefill session ' + IntToStr(SessionPos) + ' caches ' +
        IntToStr(Sessions[SessionPos].MaxCacheLen()) + ' ids, the prompt has ' +
        IntToStr(TokenCount) + '.');
  for SessionPos := 0 to LastSession - 1 do
  begin
    Width := Sessions[SessionPos].Net.Layers[0].Output.SizeX;
    if Width < 2 then
      MMError('a wider prefill session has width ' + IntToStr(Width) + '.');
  end;
  OwnSnap := nil;
  if Snap = nil then
  begin
    OwnSnap := TNNetDecoderSessionSnapshot.Create;
    Snap := OwnSnap;
  end;
  SetLength(Windows, LastSession + 1);
  SetLength(WindowsFed, LastSession + 1);
  EntryImageCursor := ImageCursor;
  EntryAudioCursor := AudioCursor;
  ActiveSession := Sessions[LastSession];
  try
    for SessionPos := 0 to LastSession do
      Windows[SessionPos] := TNNetVolume.Create(
        Sessions[SessionPos].Net.Layers[0].Output.SizeX, 1, 1);
    try
      if FirstPos = 0 then ActiveSession.Reset();
      // the last prompt id is left to the SeqLen-1 session, for its logits
      FeedPrefillLadder(Sessions, Windows, TokenIds, FirstPos, TokenCount - 1,
        TokenCount, Snap, ActiveSession, WindowsFed, nil, @StepWindow);
      Gemma4StepWindow(ActiveSession, Windows[LastSession], TokenIds,
        TokenCount - 1, Config, ImageTokens, AudioTokens, ImageCursor,
        AudioCursor, {ToHidden=}false);
    except
      // While a twin holds the state the last session is untouched; once it
      // has stepped, the rows it appended are cut off.
      if ActiveSession = Sessions[LastSession] then
        ActiveSession.TruncateTo(FirstPos);
      ImageCursor := EntryImageCursor;
      AudioCursor := EntryAudioCursor;
      raise;
    end;
    for SessionPos := 0 to LastSession - 1 do
      Inc(Result, WindowsFed[SessionPos] * Windows[SessionPos].SizeX);
  finally
    for SessionPos := 0 to LastSession do Windows[SessionPos].Free;
    OwnSnap.Free;
  end;
end;

procedure Gemma4MultimodalRunLogits(TextNet: TNNet;
  const TokenIds: array of integer; const Config: TGemma4MultimodalConfig;
  ImageTokens, AudioTokens, Logits: TNNetVolume);
var
  Emb: TNNetEmbedding;
  InV: TNNetVolume;
  i, ICur, ACur: integer;
begin
  Emb := Gemma4TextEmbedding(TextNet);
  if Length(TokenIds) <> TextNet.Layers[0].Output.SizeX then
    MMError('the prompt length ' + IntToStr(Length(TokenIds)) +
      ' differs from the decoder''s SeqLen ' +
      IntToStr(TextNet.Layers[0].Output.SizeX) + '.');
  InV := TNNetVolume.Create(Length(TokenIds), 1, 1);
  try
    for i := 0 to High(TokenIds) do
      if Gemma4IsPlaceholder(Config, TokenIds[i]) then
        InV.FData[i] := Config.Text.PadTokenId
      else InV.FData[i] := TokenIds[i];
    ICur := 0;
    ACur := 0;
    Emb.ClearRowOverrides();
    Gemma4ArmSoftTokens(Emb, TokenIds, 0, Length(TokenIds), Config,
      ImageTokens, AudioTokens, ICur, ACur);
    try
      if ((ImageTokens <> nil) and (ICur <> ImageTokens.SizeX)) or
         ((AudioTokens <> nil) and (ACur <> AudioTokens.SizeX)) then
        MMError('fewer placeholders in the prompt than soft tokens.');
      TextNet.Compute(InV);
    finally
      Emb.ClearRowOverrides();
    end;
    TextNet.GetOutput(Logits);
  finally
    InV.Free;
  end;
end;

end.
