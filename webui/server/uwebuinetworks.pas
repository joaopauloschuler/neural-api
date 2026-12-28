unit uwebuinetworks;

(*
uwebuinetworks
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

// uwebuinetworks -- image classifier networks built by hand in WebUIServer:
//   GET  /api/networks         the layer kinds, their settings, the limits and
//                              the starting stacks
//   POST /api/networks/check   optional layers, dataset or categories and input size
// A layer list names layers in the page's words ("kind" and settings, never a
// Pascal class name). BuildClassifierNetwork adds the input layer, the listed
// layers and the category layer to a TNNet with the library's own layers,
// refusing a layer above the limits before it allocates it; the check and the
// training job (uwebuiclassifiers) both build through it.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, neuralnetwork, uwebuihttp,
  uwebuidatasets;

const
  csWebUINetworksPath = '/api/networks';
  csWebUINetworkCheckPath = '/api/networks/check';
  // The listed layers (the input and category layers not counted): the
  // ready-made network has 11; each check builds every one of them.
  csWebUIMaxNetworkLayers = 32;
  // All weights together: the library writes about 13 bytes per weight into
  // classifier.nn (text), so at most about 65 MB of model file.
  csWebUIMaxNetworkWeights = 5000000;
  // What one convolution works on: its padded input positions times (its
  // kernel's values plus its filters), about 64 MB of single floats.
  csWebUIMaxLayerValues = 16777216;
  // All values the layers hold (outputs, dropout masks, convolutions' prepared
  // inputs; IsLayerAllowed counts them): about 20 times the ready-made network.
  csWebUIMaxNetworkValues = 64 * 1024 * 1024;
  // Checks building a network at the same time; more answer 429 busy.
  csWebUIMaxNetworkChecks = 2;
  // A check's body: a list of 32 layers with every setting is about 4 KB.
  csWebUIMaxNetworkBodyBytes = 64 * 1024;
  // The category count of a check that names neither a dataset nor a count.
  csWebUINetworkDefaultCategories = 10;

type
  TWebUILayerKind = (wlkConvolution, wlkMaxPool, wlkAveragePool,
    wlkNormalisation, wlkDropout, wlkFullyConnected);
  // A setting of a layer; choice settings hold the position of their choice.
  TWebUILayerSetting = (wlsFilters, wlsFilterSize, wlsStride, wlsPadding,
    wlsActivation, wlsPoolSize, wlsMethod, wlsPercent, wlsUnits);
  TWebUILayerSettings = set of TWebUILayerSetting;

  // One checked layer of a list.
  TWebUILayerSpec = record
    Kind: TWebUILayerKind;
    Values: array[TWebUILayerSetting] of integer;
  end;
  TWebUILayerSpecArray = array of TWebUILayerSpec;

  // The first error of a list: Position is the layer's (1 = the first listed,
  // the input layer is 0, the category layer the count + 1), -1 the whole list.
  TWebUINetworkError = record
    Position: integer;
    Code, Text: string;
  end;

  TWebUINetworksFeature = class(TWebUIFeature)
  private
    FDatasets: TWebUIDatasetStore;
    procedure HandleVocabulary(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleCheck(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // Not owned; must outlive the server.
    constructor Create(ADatasets: TWebUIDatasetStore);
    procedure RegisterRoutes(); override;
  end;

const
  csWebUILayerKindIds: array[TWebUILayerKind] of string = ('convolution',
    'max_pool', 'average_pool', 'normalisation', 'dropout', 'fully_connected');

// The layers of List (a JSON array), each setting checked as a whole number
// in range or a listed choice before any use; false with the first error.
function ReadNetworkLayers(List: TJSONData; out Specs: TWebUILayerSpecArray;
  out Error: TWebUINetworkError): boolean;
// Both dimensions together, defaulting to the dataset's uniform size or 64 x 64.
function ReadClassifierInputSize(RequestObject: TJSONObject;
  const Resolution: TWebUIDatasetResolution; out InputWidth, InputHeight: integer;
  out Error: TWebUINetworkError): boolean;
function IsValidClassifierInputSize(InputWidth, InputHeight: integer): boolean;
// Adds to the empty NN the input layer, Specs and the category layer of
// CategoryCount outputs; Report (nil: none) gets each layer's size and weights.
function BuildClassifierNetwork(NN: TNNet; const Specs: TWebUILayerSpecArray;
  CategoryCount, InputWidth, InputHeight: integer; Report: TJSONArray;
  out Error: TWebUINetworkError): boolean; overload;
function BuildClassifierNetwork(NN: TNNet; const Specs: TWebUILayerSpecArray;
  CategoryCount: integer; Report: TJSONArray;
  out Error: TWebUINetworkError): boolean; overload;
// Builds Specs in a TNNet of its own, then frees it; nil (busy) when
// csWebUIMaxNetworkChecks builds run already. Owned by the caller.
function CheckClassifierNetwork(const Specs: TWebUILayerSpecArray;
  CategoryCount, InputWidth, InputHeight: integer): TJSONObject; overload;
function CheckClassifierNetwork(const Specs: TWebUILayerSpecArray;
  CategoryCount: integer): TJSONObject; overload;
// With NN already built, how many training workers fit alongside the fit's
// two averaging copies. Zero means that even one worker would exceed the budget.
function ClassifierTrainingThreadLimit(NN: TNNet): integer;
// The 429 network_check_busy sentence of CheckClassifierNetwork's nil.
function NetworkChecksBusyText(): string;
// The list as the training record and starting stacks give it: every setting.
function LayerSpecsJSON(const Specs: TWebUILayerSpecArray): TJSONArray;
// The layers, input size and class count of Structure (TNNet's structure text of
// a network of BuildClassifierNetwork); false for a layer it does not build.
function ReadSavedNetworkLayers(const Structure: string;
  out Specs: TWebUILayerSpecArray;
  out InputWidth, InputHeight, CategoryCount: integer): boolean;
// THistoricalNets.AddSimpleImageClassifier's layers between its input and its
// category layer, in the list's words.
function ReadyMadeLayerSpecs(): TWebUILayerSpecArray;
// The GET /api/networks reply without now_ms.
function NetworkVocabularyJSON(): TJSONObject;

implementation

uses
  {$IFDEF LINUX}BaseUnix,{$ENDIF} Math, StrUtils, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs, uwebuiclassifiers, uwebuiuploads, neuralchathttp, neuralvolume,
  neuralthread;

const
  csLayerKindNames: array[TWebUILayerKind] of string = ('convolution',
    'max pool', 'average pool', 'normalisation', 'dropout', 'fully connected');
  csLayerKindSettings: array[TWebUILayerKind] of TWebUILayerSettings = (
    [wlsFilters, wlsFilterSize, wlsStride, wlsPadding, wlsActivation],
    [wlsPoolSize], [wlsPoolSize], [wlsMethod], [wlsPercent],
    [wlsUnits, wlsActivation]);
  csSettingIds: array[TWebUILayerSetting] of string = ('filters', 'size',
    'stride', 'padding', 'activation', 'size', 'method', 'percent', 'units');
  csSettingCaptions: array[TWebUILayerSetting] of string = ('the number of' +
    ' filters', 'the filter size', 'the stride', 'the padding', 'the' +
    ' activation', 'the pool size', 'the method', 'the dropout percentage',
    'the number of units');
  // Whole-number settings: from, to, default (wlsPadding: up to the filter size
  // - 1, default the filter size div 2); choices: the default's position.
  csSettingLow: array[TWebUILayerSetting] of integer = (1, 1, 1, 0, 0, 2, 0,
    0, 1);
  csSettingHigh: array[TWebUILayerSetting] of integer = (512, 11, 4, 10, 1, 8,
    1, 5, 4096);
  csSettingDefault: array[TWebUILayerSetting] of integer = (32, 3, 1, 1, 0, 2,
    0, 5, 128);
  csActivationChoices: array[0..1] of string = ('relu', 'linear');
  csMethodChoices: array[0..1] of string = ('whole', 'per_channel');
  // TNNetDropout keeps one value in Round(1 / rate): 20, 10, 5, 4, 3, 2.
  csPercentChoices: array[0..5] of integer = (5, 10, 20, 25, 33, 50);

// "Layer 3 (max pool)", "The class layer", "The input layer".
function LayerWords(Position, LayerCount: integer; Kind: TWebUILayerKind):
  string;
begin
  if Position = 0 then Result := 'The input layer'
  else if Position > LayerCount then Result := 'The class layer'
  else Result := Format('Layer %d (%s)', [Position, csLayerKindNames[Kind]]);
end;

function SetError(Position: integer; const Code, Text: string;
  out Error: TWebUINetworkError): boolean;
begin
  Error.Position := Position;
  Error.Code := Code;
  Error.Text := Text;
  Result := false;
end;

function IsValidClassifierInputSize(InputWidth, InputHeight: integer): boolean;
begin
  try
    Result := CheckImageSize(InputWidth, InputHeight, csWebUIMaxUploadSide,
      csWebUIMaxUploadPixels) > 0;
  except
    on E: EWebUIUploadRefused do Result := false;
  end;
end;

function InvalidInputSize(out Error: TWebUINetworkError): boolean;
begin
  Result := SetError(0, 'input_size_invalid', Format('Give both "input_width"' +
    ' and "input_height" as whole numbers from 1 to %d. The input may have' +
    ' at most %s pixels.', [csWebUIMaxUploadSide,
    GroupedNumber(csWebUIMaxUploadPixels)]), Error);
end;

function ReadClassifierInputSize(RequestObject: TJSONObject;
  const Resolution: TWebUIDatasetResolution; out InputWidth, InputHeight: integer;
  out Error: TWebUINetworkError): boolean;
var
  WidthNode, HeightNode: TJSONData;
begin
  Error := Default(TWebUINetworkError);
  WidthNode := RequestObject.Find('input_width');
  HeightNode := RequestObject.Find('input_height');
  if (WidthNode <> nil) or (HeightNode <> nil) then
  begin
    if not IsWebUINumberIn(WidthNode, 1, csWebUIMaxUploadSide, true) or
      not IsWebUINumberIn(HeightNode, 1, csWebUIMaxUploadSide, true) then
      Exit(InvalidInputSize(Error));
    InputWidth := Round(WidthNode.AsFloat);
    InputHeight := Round(HeightNode.AsFloat);
  end
  else if Resolution.IsUniform() then
  begin
    InputWidth := Resolution.MinWidth;
    InputHeight := Resolution.MinHeight;
  end
  else
  begin
    InputWidth := csWebUIClassifierInputSide;
    InputHeight := csWebUIClassifierInputSide;
  end;
  if not IsValidClassifierInputSize(InputWidth, InputHeight) then
    Exit(InvalidInputSize(Error));
  Result := true;
end;

// The texts a choice setting (or wlsPercent) takes, in position order.
function SettingChoices(Setting: TWebUILayerSetting): SysUtils.TStringArray;
var
  ChoicePos: integer;
begin
  Result := nil;
  case Setting of
    wlsActivation:
      begin
        SetLength(Result, Length(csActivationChoices));
        for ChoicePos := 0 to High(csActivationChoices) do
          Result[ChoicePos] := csActivationChoices[ChoicePos];
      end;
    wlsMethod:
      begin
        SetLength(Result, Length(csMethodChoices));
        for ChoicePos := 0 to High(csMethodChoices) do
          Result[ChoicePos] := csMethodChoices[ChoicePos];
      end;
    wlsPercent:
      begin
        SetLength(Result, Length(csPercentChoices));
        for ChoicePos := 0 to High(csPercentChoices) do
          Result[ChoicePos] := IntToStr(csPercentChoices[ChoicePos]);
      end;
  end;
end;

// Layer Position of a list (Node), checked; false with the error.
function ReadLayer(Node: TJSONData; Position: integer;
  out Spec: TWebUILayerSpec; out Error: TWebUINetworkError): boolean;
var
  LayerObject: TJSONObject;
  KindNode, Value: TJSONData;
  Kind: TWebUILayerKind;
  Setting: TWebUILayerSetting;
  Names, Choices: SysUtils.TStringArray;
  FieldPos, HighValue, ChoicePos: integer;
  Prefix, RangeNote, ValueText: string;
  IsKnown: boolean;
begin
  Spec := Default(TWebUILayerSpec);
  if not (Node is TJSONObject) then
    Exit(SetError(Position, 'layer_invalid', Format('Layer %d is not a layer:' +
      ' each item of the list is an object with a "kind".', [Position]),
      Error));
  LayerObject := TJSONObject(Node);
  KindNode := LayerObject.Find('kind');
  IsKnown := false;
  if KindNode is TJSONString then
    for Kind := Low(TWebUILayerKind) to High(TWebUILayerKind) do
      if KindNode.AsString = csWebUILayerKindIds[Kind] then
      begin
        Spec.Kind := Kind;
        IsKnown := true;
      end;
  if not IsKnown then
    Exit(SetError(Position, 'unknown_kind', Format('Layer %d has no kind this' +
      ' program builds. The kinds are %s.', [Position, WebUIListText(
      csWebUILayerKindIds, true, ' and ')]), Error));
  Prefix := LayerWords(Position, MaxInt, Spec.Kind);
  Names := nil;
  for Setting in csLayerKindSettings[Spec.Kind] do
  begin
    SetLength(Names, Length(Names) + 1);
    Names[High(Names)] := csSettingIds[Setting];
  end;
  for FieldPos := 0 to LayerObject.Count - 1 do
    if (LayerObject.Names[FieldPos] <> 'kind') and
      not IsStringInList(LayerObject.Names[FieldPos], Names) then
      Exit(SetError(Position, 'unknown_setting', Format('%s has a setting' +
        ' "%s", which a %s does not take. Its settings are %s.', [Prefix,
        WebUIOneLineStart(LayerObject.Names[FieldPos], 40),
        csLayerKindNames[Spec.Kind], WebUIListText(Names, true, ' and ')]),
        Error));
  for Setting in csLayerKindSettings[Spec.Kind] do
  begin
    Value := FindRequestValue(LayerObject, csSettingIds[Setting]);
    Choices := SettingChoices(Setting);
    if Choices <> nil then
    begin
      // A choice: words, or the dropout percentage as a whole number.
      ChoicePos := csSettingDefault[Setting];
      if Value <> nil then
      begin
        ValueText := '';
        if (Setting <> wlsPercent) and (Value is TJSONString) then
          ValueText := Value.AsString
        else if (Setting = wlsPercent) and IsWebUINumberIn(Value, 1, 100, true)
          then ValueText := IntToStr(Round(Value.AsFloat));
        ChoicePos := IndexStr(ValueText, Choices);
      end;
      if ChoicePos < 0 then
      begin
        if Setting = wlsPercent then
          Exit(SetError(Position, 'setting_invalid', Format('%s: %s must be' +
            ' %s (the library drops one value in 20, 10, 5, 4, 3 or 2).',
            [Prefix, csSettingCaptions[Setting], WebUIListText(Choices, false,
            ' or ')]), Error));
        Exit(SetError(Position, 'setting_invalid', Format('%s: %s must be %s.',
          [Prefix, csSettingCaptions[Setting], WebUIListText(Choices, true,
          ' or ')]), Error));
      end;
      if Setting = wlsPercent then
        Spec.Values[Setting] := csPercentChoices[ChoicePos]
      else Spec.Values[Setting] := ChoicePos;
      continue;
    end;
    HighValue := csSettingHigh[Setting];
    RangeNote := '';
    if Setting = wlsPadding then
    begin
      HighValue := Spec.Values[wlsFilterSize] - 1;
      RangeNote := ', less than the filter size';
    end;
    if Value = nil then
    begin
      if Setting = wlsPadding then
        Spec.Values[Setting] := Spec.Values[wlsFilterSize] div 2
      else Spec.Values[Setting] := csSettingDefault[Setting];
      continue;
    end;
    if not IsWebUINumberIn(Value, csSettingLow[Setting], HighValue, true) then
      Exit(SetError(Position, 'setting_invalid', Format('%s: %s must be a' +
        ' whole number from %d to %d%s.', [Prefix, csSettingCaptions[Setting],
        csSettingLow[Setting], HighValue, RangeNote]), Error));
    Spec.Values[Setting] := Round(Value.AsFloat);
  end;
  Result := true;
end;

function ReadNetworkLayers(List: TJSONData; out Specs: TWebUILayerSpecArray;
  out Error: TWebUINetworkError): boolean;
var
  LayerPos: integer;
begin
  Specs := nil;
  Error := Default(TWebUINetworkError);
  Error.Position := -1;
  if not (List is TJSONArray) then
    Exit(SetError(-1, 'layers_invalid', '"layers" must be a list of layers.',
      Error));
  if List.Count > csWebUIMaxNetworkLayers then
    Exit(SetError(-1, 'too_many_layers', Format('The network has %d layers;' +
      ' the limit is %d. Remove some layers.', [List.Count,
      csWebUIMaxNetworkLayers]), Error));
  SetLength(Specs, List.Count);
  for LayerPos := 0 to List.Count - 1 do
    if not ReadLayer(List.Items[LayerPos], LayerPos + 1, Specs[LayerPos],
      Error) then
    begin
      Specs := nil;
      Exit(false);
    end;
  Result := true;
end;

// The library layer of Spec, not yet added.
function CreateLibraryLayer(const Spec: TWebUILayerSpec): TNNetLayer;
var
  IsLinear: boolean;
begin
  IsLinear := Spec.Values[wlsActivation] = 1;
  case Spec.Kind of
    wlkConvolution:
      if IsLinear then
        Result := TNNetConvolutionLinear.Create(Spec.Values[wlsFilters],
          Spec.Values[wlsFilterSize], Spec.Values[wlsPadding],
          Spec.Values[wlsStride])
      else
        Result := TNNetConvolutionReLU.Create(Spec.Values[wlsFilters],
          Spec.Values[wlsFilterSize], Spec.Values[wlsPadding],
          Spec.Values[wlsStride]);
    wlkMaxPool: Result := TNNetMaxPool.Create(Spec.Values[wlsPoolSize]);
    wlkAveragePool: Result := TNNetAvgPool.Create(Spec.Values[wlsPoolSize]);
    wlkNormalisation:
      if Spec.Values[wlsMethod] = 1 then
        Result := TNNetChannelStdNormalization.Create()
      else Result := TNNetMovingStdNormalization.Create();
    wlkDropout: Result := TNNetDropout.Create(Spec.Values[wlsPercent] / 100);
  else
    if IsLinear then
      Result := TNNetFullConnectLinear.Create(Spec.Values[wlsUnits])
    else Result := TNNetFullConnectReLU.Create(Spec.Values[wlsUnits]);
  end;
end;

// NN.AddLayer(Layer); Layer is freed when the library raises before keeping it.
function AddOwnedLayer(NN: TNNet; Layer: TNNetLayer): TNNetLayer;
begin
  try
    Result := NN.AddLayer(Layer);
  except
    if NN.Layers.IndexOf(Layer) < 0 then Layer.Free;
    raise;
  end;
end;

type
  TWebUILayerSize = record
    Width, Height, Depth: integer;
    Weights: int64;
  end;
  TWebUILayerSizes = array[0..csWebUIMaxNetworkLayers + 1] of TWebUILayerSize;

// CountWeights omits the biases of the convolution and fully connected layers.
function LayerReportJSON(Position: integer; const KindId: string;
  const Size: TWebUILayerSize): TJSONObject;
var
  Parameters: int64;
begin
  Result := TJSONObject.Create(['position', Position, 'kind', KindId,
    'output', TJSONObject.Create(['width', Size.Width, 'height',
    Size.Height, 'depth', Size.Depth])]);
  Result.Add('weights', TJSONInt64Number.Create(Size.Weights));
  Parameters := Size.Weights;
  if KindId = csWebUILayerKindIds[wlkConvolution] then Inc(Parameters, Size.Depth)
  else if (KindId = csWebUILayerKindIds[wlkFullyConnected]) or
    (KindId = 'categories') then Inc(Parameters, Size.Width);
  Result.Add('parameters', TJSONInt64Number.Create(Parameters));
end;

// False with the error when a layer of LayerWeights weights after Prior
// weights passes csWebUIMaxNetworkWeights.
function IsWithinWeights(Position, LayerCount: integer; Kind: TWebUILayerKind;
  Prior, LayerWeights: int64; out Error: TWebUINetworkError): boolean;
begin
  Result := Prior + LayerWeights <= csWebUIMaxNetworkWeights;
  if not Result then
    SetError(Position, 'too_many_weights', Format('%s: its %s weights would' +
      ' bring the network to %s weights; the limit is %s. Use fewer filters or' +
      ' units, or make the picture smaller before it (a pool or a stride).',
      [LayerWords(Position, LayerCount, Kind), GroupedNumber(LayerWeights),
      GroupedNumber(Prior + LayerWeights), GroupedNumber(
      csWebUIMaxNetworkWeights)]), Error);
end;

// The ceiling of Size / Divisor.
function CeilDiv(Size, Divisor: int64): int64;
begin
  Result := (Size + Divisor - 1) div Divisor;
end;

function IsWithinValues(Position: integer; const Words: string;
  var HeldValues: int64; LayerValues: int64; out Error: TWebUINetworkError): boolean;
begin
  if HeldValues + LayerValues > csWebUIMaxNetworkValues then
    Exit(SetError(Position, 'network_too_large', Format('%s: it would bring' +
      ' the values the network holds to %s; the limit is %s. Use fewer' +
      ' filters or layers, or make the picture smaller earlier (a pool or a' +
      ' stride).', [Words, GroupedNumber(HeldValues + LayerValues),
      GroupedNumber(csWebUIMaxNetworkValues)]), Error));
  Inc(HeldValues, LayerValues);
  Result := true;
end;

// Check sizes before allocating any layer. The builder checks every accepted
// shape and weight count against the library before adding the next layer.
function IsLayerAllowed(const Spec: TWebUILayerSpec; const Prev: TWebUILayerSize;
  Position, LayerCount: integer; PriorWeights: int64; var HeldValues: int64;
  out Size: TWebUILayerSize; out Error: TWebUINetworkError): boolean;
var
  Words: string;
  InputX, InputY, InputDepth, Window, Padding, Stride: int64;
  Values, OutputX, OutputY, LayerValues: int64;
begin
  Words := LayerWords(Position, LayerCount, Spec.Kind);
  InputX := Prev.Width;
  InputY := Prev.Height;
  InputDepth := Prev.Depth;
  Size := Prev;
  Size.Weights := 0;
  LayerValues := InputX * InputY * InputDepth;
  Window := 0;
  Padding := 0;
  if Spec.Kind = wlkConvolution then
  begin
    Window := Spec.Values[wlsFilterSize];
    Padding := Spec.Values[wlsPadding];
  end
  else if Spec.Kind in [wlkMaxPool, wlkAveragePool] then
    Window := Spec.Values[wlsPoolSize];
  if (Window > InputX + 2 * Padding) or (Window > InputY + 2 * Padding) then
    Exit(SetError(Position, 'picture_too_small', Format('%s: the picture' +
      ' reaching it is %d x %d, smaller than its size %d, so it would not' +
      ' do its work. Remove it, make its size smaller, or keep more of' +
      ' the picture in the layers before it.', [Words, InputX, InputY,
      Window]), Error));
  case Spec.Kind of
    wlkConvolution:
      begin
        Size.Depth := Spec.Values[wlsFilters];
        Size.Weights := Size.Depth * Window * Window * InputDepth;
        Stride := Spec.Values[wlsStride];
        Size.Width := CeilDiv(InputX + 2 * Padding - Window + 1, Stride);
        Size.Height := CeilDiv(InputY + 2 * Padding - Window + 1, Stride);
        // Keep the padded upper bounds for the working buffers.
        OutputX := CeilDiv(InputX + 2 * Padding, Stride);
        OutputY := CeilDiv(InputY + 2 * Padding, Stride);
        LayerValues := OutputX * OutputY * Size.Depth;
        if (Window > 1) or (Padding > 0) or (Stride > 1) then
          Inc(LayerValues, OutputX * OutputY * Window * Window * InputDepth +
            (InputX + 2 * Padding) * (InputY + 2 * Padding) * InputDepth);
      end;
    wlkMaxPool, wlkAveragePool:
      begin
        Size.Width := CeilDiv(InputX, Window);
        Size.Height := CeilDiv(InputY, Window);
        LayerValues := int64(Size.Width) * Size.Height * InputDepth;
      end;
    wlkDropout: LayerValues := 2 * LayerValues; // output and mask
    wlkFullyConnected:
      begin
        Size.Width := Spec.Values[wlsUnits];
        Size.Height := 1;
        Size.Depth := 1;
        Size.Weights := Size.Width * LayerValues;
        LayerValues := Size.Width;
      end;
    wlkNormalisation:
      if Spec.Values[wlsMethod] = 1 then Size.Weights := 2 * InputDepth
      else Size.Weights := 3;
  end;
  if not IsWithinWeights(Position, LayerCount, Spec.Kind, PriorWeights,
    Size.Weights, Error) then Exit(false);
  if Spec.Kind = wlkConvolution then
  begin
    Values := (InputX + 2 * Padding) * (InputY + 2 * Padding) *
      (Window * Window * InputDepth + Size.Depth);
    if Values > csWebUIMaxLayerValues then
      Exit(SetError(Position, 'layer_too_large', Format('%s: it would work' +
        ' on %s values at once; the limit is %s. Use fewer filters or a' +
        ' smaller filter size, or make the picture smaller before it.',
        [Words, GroupedNumber(Values), GroupedNumber(
        csWebUIMaxLayerValues)]), Error));
  end;
  Result := IsWithinValues(Position, Words, HeldValues, LayerValues, Error);
end;

// A spec of Kind with Setting at Value (no setting: Kind's own only).
function OneSettingSpec(Kind: TWebUILayerKind; Setting: TWebUILayerSetting;
  Value: integer): TWebUILayerSpec;
begin
  Result := Default(TWebUILayerSpec);
  Result.Kind := Kind;
  Result.Values[Setting] := Value;
end;

function CheckLayerSizes(const Specs: TWebUILayerSpecArray;
  CategoryCount, InputWidth, InputHeight: integer; out Sizes: TWebUILayerSizes;
  out Error: TWebUINetworkError): boolean;
var
  LayerPos, LayerCount: integer;
  TotalWeights, HeldValues: int64;
  CategoryLayer: TWebUILayerSpec;
begin
  LayerCount := Length(Specs);
  Sizes[0].Width := InputWidth;
  Sizes[0].Height := InputHeight;
  Sizes[0].Depth := 3;
  Sizes[0].Weights := 0;
  HeldValues := 0;
  if not IsWithinValues(0, 'The input layer', HeldValues,
    int64(InputWidth) * InputHeight * 3, Error) then Exit(false);
  TotalWeights := 0;
  for LayerPos := 1 to LayerCount do
  begin
    if not IsLayerAllowed(Specs[LayerPos - 1], Sizes[LayerPos - 1], LayerPos,
      LayerCount, TotalWeights, HeldValues, Sizes[LayerPos], Error) then Exit(false);
    Inc(TotalWeights, Sizes[LayerPos].Weights);
  end;
  CategoryLayer := OneSettingSpec(wlkFullyConnected, wlsUnits, CategoryCount);
  if not IsLayerAllowed(CategoryLayer, Sizes[LayerCount], LayerCount + 1,
    LayerCount, TotalWeights, HeldValues, Sizes[LayerCount + 1], Error) then
    Exit(false);
  // Softmax holds another output of the same size.
  Result := IsWithinValues(LayerCount + 1, 'The class layer', HeldValues,
    CategoryCount, Error);
end;

function BuildClassifierNetwork(NN: TNNet; const Specs: TWebUILayerSpecArray;
  CategoryCount: integer; Report: TJSONArray;
  out Error: TWebUINetworkError): boolean;
begin
  Result := BuildClassifierNetwork(NN, Specs, CategoryCount,
    csWebUIClassifierInputSide, csWebUIClassifierInputSide, Report, Error);
end;

function BuildClassifierNetwork(NN: TNNet; const Specs: TWebUILayerSpecArray;
  CategoryCount, InputWidth, InputHeight: integer; Report: TJSONArray;
  out Error: TWebUINetworkError): boolean;
var
  Layer: TNNetLayer;
  LayerPos, LayerCount, MaxLayerPos: integer;
  Sizes: TWebUILayerSizes;
  Weights: int64;
  Words, KindId: string;
begin
  Error := Default(TWebUINetworkError);
  Error.Position := -1;
  if not IsValidClassifierInputSize(InputWidth, InputHeight) then
    Exit(InvalidInputSize(Error));
  if not InRange(CategoryCount, csWebUIMinDatasetCategories,
    csWebUIMaxDatasetCategories) then
    Exit(SetError(-1, 'categories_out_of_range', Format('"categories" must be' +
      ' a whole number from %d to %d.', [csWebUIMinDatasetCategories,
      csWebUIMaxDatasetCategories]), Error));
  LayerCount := Length(Specs);
  if LayerCount > csWebUIMaxNetworkLayers then
    Exit(SetError(-1, 'too_many_layers', Format('The network has %d layers;' +
      ' the limit is %d. Remove some layers.', [LayerCount,
      csWebUIMaxNetworkLayers]), Error));
  Result := CheckLayerSizes(Specs, CategoryCount, InputWidth, InputHeight,
    Sizes, Error);
  if Result then MaxLayerPos := LayerCount + 1
  else if Report <> nil then MaxLayerPos := Error.Position - 1
  else exit;
  try
    for LayerPos := 0 to MaxLayerPos do
    begin
      if LayerPos = 0 then
      begin
        Words := 'The input layer';
        KindId := 'input';
      end
      else if LayerPos > LayerCount then
      begin
        Words := 'The class layer';
        KindId := 'categories';
      end
      else
      begin
        Words := LayerWords(LayerPos, LayerCount, Specs[LayerPos - 1].Kind);
        KindId := csWebUILayerKindIds[Specs[LayerPos - 1].Kind];
      end;
      if Result then
      begin
        if LayerPos = 0 then Layer := TNNetInput.Create(InputWidth, InputHeight, 3)
        else if LayerPos > LayerCount then
          Layer := TNNetFullConnectLinear.Create(CategoryCount)
        else Layer := CreateLibraryLayer(Specs[LayerPos - 1]);
        Layer := AddOwnedLayer(NN, Layer);
        Weights := Layer.CountWeights();
        if LayerPos > LayerCount then
          Layer := AddOwnedLayer(NN, TNNetSoftMax.Create({SkipBackpropDerivative=}1));
        if (Layer.Output.SizeX <> Sizes[LayerPos].Width) or
          (Layer.Output.SizeY <> Sizes[LayerPos].Height) or
          (Layer.Output.Depth <> Sizes[LayerPos].Depth) or
          (Weights <> Sizes[LayerPos].Weights) then
          Exit(SetError(LayerPos, 'build_failed', Words +
            ': the library produced an unexpected size or weight count.', Error));
      end;
      if Report <> nil then
        Report.Add(LayerReportJSON(LayerPos, KindId, Sizes[LayerPos]));
    end;
  except
    on E: EOutOfMemory do
      Result := SetError(LayerPos, 'build_failed', Words + ': there was not' +
        ' enough memory to build it. Make the network smaller.', Error);
    on E: Exception do
    begin
      // The library's message names Pascal classes: the server log only.
      WriteLn(Format('Error: a network check could not build layer %d: %s: %s',
        [LayerPos, E.ClassName, E.Message]));
      Result := SetError(LayerPos, 'build_failed', Words + ': the library' +
        ' could not build it. Change its settings or remove it.', Error);
    end;
  end;
end;

var
  NetworkCheckSlots: TWebUIBodySlots;

// One trainable CPU copy, including weights, gradients, two Adam moments
// and the large working buffers that NonWeightBytes omits before Compute.
function EstimatedClassifierBytes(NN: TNNet): int64;
const
  // Allow for allocator bookkeeping and alignment on each heap allocation.
  AllocationOverhead = 4 * SizeOf(Pointer);
  ArrayHeaderBytes = SizeOf(PtrInt) + SizeOf(SizeInt);
var
  LayerPos, Padding: integer;
  Layer: TNNetLayer;
  ExtraValues, NeuronBytes, ObjectBytes: int64;
begin
  // TNNetNeuron.Create allocates five TNNetVolumes, each with a separate
  // data array. These allocations dominate layers with short weight rows.
  NeuronBytes := TNNetNeuron.InstanceSize + AllocationOverhead +
    5 * (TNNetVolume.InstanceSize + ArrayHeaderBytes + 2 * AllocationOverhead);
  ObjectBytes := NN.InstanceSize + NN.CountNeurons() * NeuronBytes;
  ExtraValues := 4 * NN.CountWeights();
  for LayerPos := 0 to NN.Layers.Count - 1 do
  begin
    Layer := NN.Layers[LayerPos];
    Inc(ObjectBytes, Layer.InstanceSize);
    if Layer is TNNetConvolution then
    begin
      // Raw and bias outputs plus a copy of the input when padded.
      Inc(ExtraValues, 2 * int64(Layer.Output.Size));
      Padding := TNNetConvolution(Layer).PaddingY;
      if Padding > 0 then
        Inc(ExtraValues, (int64(Layer.PrevLayer.Output.SizeX) + 2 * Padding) *
          (Layer.PrevLayer.Output.SizeY + 2 * Padding) * Layer.PrevLayer.Output.Depth);
    end
    else if Layer is TNNetDropout then Inc(ExtraValues, Layer.Output.Size)
    else if Layer is TNNetAvgPool then
      Inc(ExtraValues, int64(Layer.PrevLayer.Output.SizeX) * Layer.PrevLayer.Output.Depth)
    else if Layer is TNNetMaxPool then
      Inc(ExtraValues, 2 * int64(Layer.Output.Size)); // X and Y positions
  end;
  Result := ObjectBytes + NN.NonWeightBytes() + ExtraValues * csNeuralFloatSize;
end;

function ClassifierTrainingThreadLimit(NN: TNNet): integer;
var
  AvailableBytes, CopyBytes, WorkerBytes: int64;
  {$IFDEF LINUX}
  Limit: TRLimit;
  AddressBytes: int64;
  {$ENDIF}
begin
  AvailableBytes := ReadProcFieldKB('/proc/meminfo', 'MemAvailable') * 1024;
  {$IFDEF LINUX}
  Limit := Default(TRLimit);
  AddressBytes := ProcessStatusKB('VmSize') * 1024;
  if (AddressBytes >= 0) and (fpGetRLimit(RLIMIT_AS, @Limit) = 0) and
    (Limit.rlim_cur < High(int64)) then
  begin
    AddressBytes := Max(int64(0), int64(Limit.rlim_cur) - AddressBytes);
    if (AvailableBytes < 0) or (AddressBytes < AvailableBytes) then
      AvailableBytes := AddressBytes;
  end;
  {$ENDIF}
  // Keep half free for other jobs, allocations and model saves. Without a
  // memory reading, budget four times the network value limit (1 GiB).
  if AvailableBytes >= 0 then AvailableBytes := AvailableBytes div 2
  else AvailableBytes := 4 * csWebUIMaxNetworkValues * csNeuralFloatSize;
  CopyBytes := EstimatedClassifierBytes(NN);
  // FAvgWeight and FAvgWeights[0] are additional copies. A worker also loads
  // one decoded picture and its RGB volume.
  Dec(AvailableBytes, 2 * CopyBytes);
  WorkerBytes := CopyBytes + 2 * int64(NN.Layers[0].Output.Size) * csNeuralFloatSize;
  Result := Min(int64(NeuralDefaultThreadCount),
    Max(int64(0), AvailableBytes div WorkerBytes));
end;

// The "network" object of a check's reply; takes Report (the built layers).
function NetworkReplyJSON(CategoryCount, InputWidth, InputHeight: integer;
  Report: TJSONArray; const Error: TWebUINetworkError;
  EstimatedBytes, CheckMs: int64): TJSONObject;
var
  ErrorObject: TJSONObject;
  TotalWeights, TotalParameters: int64;
  ItemPos: integer;
begin
  TotalWeights := 0;
  TotalParameters := 0;
  for ItemPos := 0 to Report.Count - 1 do
  begin
    Inc(TotalWeights, Report.Objects[ItemPos].Int64s['weights']);
    Inc(TotalParameters, Report.Objects[ItemPos].Int64s['parameters']);
  end;
  Result := TJSONObject.Create(['is_valid', Error.Code = '', 'categories',
    CategoryCount, 'input_width', InputWidth, 'input_height', InputHeight,
    'layers', Report]);
  Result.Add('total_weights', TJSONInt64Number.Create(TotalWeights));
  Result.Add('total_parameters', TJSONInt64Number.Create(TotalParameters));
  if Error.Code = '' then
  begin
    Result.Add('estimated_bytes', TJSONInt64Number.Create(EstimatedBytes));
    Result.Add('error', TJSONNull.Create);
  end
  else
  begin
    Result.Add('estimated_bytes', TJSONNull.Create);
    ErrorObject := TJSONObject.Create(['code', Error.Code, 'message',
      Error.Text]);
    if Error.Position < 0 then ErrorObject.Add('position', TJSONNull.Create)
    else ErrorObject.Add('position', Error.Position);
    Result.Add('error', ErrorObject);
  end;
  Result.Add('check_ms', TJSONInt64Number.Create(CheckMs));
end;

function CheckClassifierNetwork(const Specs: TWebUILayerSpecArray;
  CategoryCount: integer): TJSONObject;
begin
  Result := CheckClassifierNetwork(Specs, CategoryCount,
    csWebUIClassifierInputSide, csWebUIClassifierInputSide);
end;

function CheckClassifierNetwork(const Specs: TWebUILayerSpecArray;
  CategoryCount, InputWidth, InputHeight: integer): TJSONObject;
var
  NN: TNNet;
  Report: TJSONArray;
  Error: TWebUINetworkError;
  StartTick: QWord;
  EstimatedBytes: int64;
begin
  if not NetworkCheckSlots.TryEnter() then Exit(nil);
  Report := TJSONArray.Create;
  try
    StartTick := GetTickCount64();
    NN := TNNet.Create();
    try
      EstimatedBytes := 0;
      if BuildClassifierNetwork(NN, Specs, CategoryCount, InputWidth,
        InputHeight, Report, Error) then
        EstimatedBytes := EstimatedClassifierBytes(NN);
    finally
      NN.Free;
    end;
    Result := NetworkReplyJSON(CategoryCount, InputWidth, InputHeight, Report,
      Error, EstimatedBytes, GetTickCount64() - StartTick);
    Report := nil;
  finally
    Report.Free;
    NetworkCheckSlots.Leave();
  end;
end;

function NetworkChecksBusyText(): string;
begin
  Result := Format('%d network checks are running already. Wait a moment,' +
    ' then try again.', [csWebUIMaxNetworkChecks]);
end;

function LayerSpecsJSON(const Specs: TWebUILayerSpecArray): TJSONArray;
var
  LayerPos: integer;
  Item: TJSONObject;
  Setting: TWebUILayerSetting;
begin
  Result := TJSONArray.Create;
  for LayerPos := 0 to High(Specs) do
  begin
    Item := TJSONObject.Create(['kind', csWebUILayerKindIds[Specs[LayerPos].Kind]]);
    for Setting in csLayerKindSettings[Specs[LayerPos].Kind] do
      case Setting of
        wlsActivation: Item.Add(csSettingIds[Setting], csActivationChoices[
          Specs[LayerPos].Values[Setting]]);
        wlsMethod: Item.Add(csSettingIds[Setting], csMethodChoices[
          Specs[LayerPos].Values[Setting]]);
      else
        Item.Add(csSettingIds[Setting], Specs[LayerPos].Values[Setting]);
      end;
    Result.Add(Item);
  end;
end;

function ReadSavedNetworkLayers(const Structure: string;
  out Specs: TWebUILayerSpecArray;
  out InputWidth, InputHeight, CategoryCount: integer): boolean;
const
  // The input layer before the listed ones; the class layer and its softmax after.
  csOtherLayers = 3;
  // Above the length of the longest list with every number written out.
  csMaxStructureLength = 16 * 1024;
var
  LayerTexts: SysUtils.TStringArray;
  // The class and the first numbers of one layer.
  LayerClass: string;
  Numbers: array[0..3] of integer;
  LayerPos: integer;
  List: TJSONArray;
  Error: TWebUINetworkError;

  // LayerText is "<previous layer>)<class>:<numbers with ;>:...".
  function ReadLayerText(const LayerText: string): boolean;
  var
    Parts, NumberTexts: SysUtils.TStringArray;
    NumberPos: integer;
  begin
    Parts := Copy(LayerText, Pos(')', LayerText) + 1, MaxInt).Split([':']);
    if Length(Parts) < 2 then Exit(false);
    LayerClass := Parts[0];
    NumberTexts := Parts[1].Split([';']);
    if Length(NumberTexts) < Length(Numbers) then Exit(false);
    for NumberPos := 0 to High(Numbers) do
      if not TryStrToInt(NumberTexts[NumberPos], Numbers[NumberPos]) then
        Exit(false);
    Result := true;
  end;

  function ReadSpec(out Spec: TWebUILayerSpec): boolean;
  var
    ChoicePos: integer;
  begin
    Spec := Default(TWebUILayerSpec);
    Result := true;
    if (LayerClass = TNNetConvolutionReLU.ClassName) or
      (LayerClass = TNNetConvolutionLinear.ClassName) then
    begin
      Spec.Kind := wlkConvolution;
      Spec.Values[wlsFilters] := Numbers[0];
      Spec.Values[wlsFilterSize] := Numbers[1];
      Spec.Values[wlsPadding] := Numbers[2];
      Spec.Values[wlsStride] := Numbers[3];
      Spec.Values[wlsActivation] := Ord(LayerClass =
        TNNetConvolutionLinear.ClassName);
    end
    else if LayerClass = TNNetMaxPool.ClassName then
      Spec := OneSettingSpec(wlkMaxPool, wlsPoolSize, Numbers[0])
    else if LayerClass = TNNetAvgPool.ClassName then
      Spec := OneSettingSpec(wlkAveragePool, wlsPoolSize, Numbers[0])
    else if LayerClass = TNNetMovingStdNormalization.ClassName then
      Spec := OneSettingSpec(wlkNormalisation, wlsMethod, 0)
    else if LayerClass = TNNetChannelStdNormalization.ClassName then
      Spec := OneSettingSpec(wlkNormalisation, wlsMethod, 1)
    else if LayerClass = TNNetDropout.ClassName then
    begin
      Spec.Kind := wlkDropout;
      for ChoicePos := 0 to High(csPercentChoices) do
        if Round(100 / csPercentChoices[ChoicePos]) = Numbers[0] then
          Spec.Values[wlsPercent] := csPercentChoices[ChoicePos];
    end
    else if (LayerClass = TNNetFullConnectReLU.ClassName) or
      (LayerClass = TNNetFullConnectLinear.ClassName) then
    begin
      Spec := OneSettingSpec(wlkFullyConnected, wlsUnits, Numbers[0]);
      Spec.Values[wlsActivation] := Ord(LayerClass =
        TNNetFullConnectLinear.ClassName);
    end
    else Result := false;
  end;

begin
  Specs := nil;
  if Length(Structure) > csMaxStructureLength then Exit(false);
  LayerTexts := Structure.Split(['#']);
  if not InRange(Length(LayerTexts) - csOtherLayers, 0,
    csWebUIMaxNetworkLayers) or not ReadLayerText(LayerTexts[0]) then
    Exit(false);
  InputWidth := Numbers[0];
  InputHeight := Numbers[1];
  SetLength(Specs, Length(LayerTexts) - csOtherLayers);
  for LayerPos := 0 to High(Specs) do
    if not ReadLayerText(LayerTexts[LayerPos + 1]) or
      not ReadSpec(Specs[LayerPos]) then Exit(false);
  if not ReadLayerText(LayerTexts[Length(LayerTexts) - 2]) then Exit(false);
  CategoryCount := Numbers[0];
  // The ranges of the settings, as of a list in a request.
  List := LayerSpecsJSON(Specs);
  try
    Result := ReadNetworkLayers(List, Specs, Error);
  finally
    List.Free;
  end;
end;

// A convolution spec.
function ConvolutionSpec(Filters, Size, Padding, Stride,
  Activation: integer): TWebUILayerSpec;
begin
  Result := Default(TWebUILayerSpec);
  Result.Kind := wlkConvolution;
  Result.Values[wlsFilters] := Filters;
  Result.Values[wlsFilterSize] := Size;
  Result.Values[wlsPadding] := Padding;
  Result.Values[wlsStride] := Stride;
  Result.Values[wlsActivation] := Activation;
end;

function ReadyMadeLayerSpecs(): TWebUILayerSpecArray;
begin
  Result := nil;
  SetLength(Result, 11);
  Result[0] := ConvolutionSpec(64, 5, 4, 1, {linear=}1);
  Result[1] := OneSettingSpec(wlkMaxPool, wlsPoolSize, 2);
  Result[2] := OneSettingSpec(wlkNormalisation, wlsMethod, {whole=}0);
  Result[3] := ConvolutionSpec(64, 3, 1, 1, 0);
  Result[4] := ConvolutionSpec(64, 3, 1, 1, 0);
  Result[5] := OneSettingSpec(wlkMaxPool, wlsPoolSize, 2);
  Result[6] := ConvolutionSpec(64, 3, 1, 1, 0);
  Result[7] := ConvolutionSpec(64, 3, 1, 1, 0);
  Result[8] := ConvolutionSpec(64, 3, 1, 2, 0);
  Result[9] := OneSettingSpec(wlkDropout, wlsPercent, 50);
  Result[10] := OneSettingSpec(wlkMaxPool, wlsPoolSize, 2);
end;

// A small stack for a first try: two 3 x 3 convolutions, each with a max pool.
function SmallLayerSpecs(): TWebUILayerSpecArray;
begin
  Result := nil;
  SetLength(Result, 4);
  Result[0] := ConvolutionSpec(16, 3, 1, 1, 0);
  Result[1] := OneSettingSpec(wlkMaxPool, wlsPoolSize, 2);
  Result[2] := ConvolutionSpec(32, 3, 1, 1, 0);
  Result[3] := OneSettingSpec(wlkMaxPool, wlsPoolSize, 2);
end;

function NetworkVocabularyJSON(): TJSONObject;
var
  Kinds, Settings, Choices: TJSONArray;
  Item: TJSONObject;
  Kind: TWebUILayerKind;
  Setting: TWebUILayerSetting;
  ChoicePos: integer;
begin
  Kinds := TJSONArray.Create;
  for Kind := Low(TWebUILayerKind) to High(TWebUILayerKind) do
  begin
    Settings := TJSONArray.Create;
    for Setting in csLayerKindSettings[Kind] do
    begin
      Item := TJSONObject.Create(['name', csSettingIds[Setting], 'caption',
        csSettingCaptions[Setting]]);
      case Setting of
        wlsActivation, wlsMethod:
          begin
            if Setting = wlsActivation then
              Choices := StringArrayJSON(csActivationChoices)
            else Choices := StringArrayJSON(csMethodChoices);
            Item.Add('choices', Choices);
            Item.Add('default', Choices.Strings[csSettingDefault[Setting]]);
          end;
        wlsPercent:
          begin
            Choices := TJSONArray.Create;
            for ChoicePos := 0 to High(csPercentChoices) do
              Choices.Add(csPercentChoices[ChoicePos]);
            Item.Add('choices', Choices);
            Item.Add('default', csPercentChoices[csSettingDefault[Setting]]);
          end;
        wlsPadding:
          begin
            Item.Add('min', csSettingLow[Setting]);
            Item.Add('max', csSettingHigh[Setting]);
            Item.Add('max_rule', 'size - 1');
            Item.Add('default_rule', 'size div 2');
          end;
      else
        Item.Add('min', csSettingLow[Setting]);
        Item.Add('max', csSettingHigh[Setting]);
        Item.Add('default', csSettingDefault[Setting]);
      end;
      Settings.Add(Item);
    end;
    Kinds.Add(TJSONObject.Create(['kind', csWebUILayerKindIds[Kind], 'name',
      csLayerKindNames[Kind], 'settings', Settings]));
  end;
  Result := TJSONObject.Create([
    'kinds', Kinds,
    'input', TJSONObject.Create(['width', csWebUIClassifierInputSide,
      'height', csWebUIClassifierInputSide, 'depth', 3]),
    'limits', TJSONObject.Create(['layers_max', csWebUIMaxNetworkLayers,
      'input_side_max', csWebUIMaxUploadSide,
      'input_pixels_max', csWebUIMaxUploadPixels,
      'weights_max', csWebUIMaxNetworkWeights,
      'layer_values_max', csWebUIMaxLayerValues,
      'network_values_max', csWebUIMaxNetworkValues,
      'checks_at_once', csWebUIMaxNetworkChecks,
      'categories_max', csWebUIMaxDatasetCategories,
      'categories_default', csWebUINetworkDefaultCategories]),
    'starting_stacks', TJSONArray.Create([
      TJSONObject.Create(['id', 'ready_made', 'name', 'Ready-made network',
        'layers', LayerSpecsJSON(ReadyMadeLayerSpecs())]),
      TJSONObject.Create(['id', 'small', 'name', 'Small network', 'layers',
        LayerSpecsJSON(SmallLayerSpecs())]),
      TJSONObject.Create(['id', 'empty', 'name', 'Empty', 'layers',
        TJSONArray.Create])])]);
end;

{ TWebUINetworksFeature }

constructor TWebUINetworksFeature.Create(ADatasets: TWebUIDatasetStore);
begin
  inherited Create;
  FDatasets := ADatasets;
end;

procedure TWebUINetworksFeature.RegisterRoutes();
var
  Rule: TWebUIBodyRule;
begin
  Handler.AddRoute('GET', csWebUINetworksPath, @HandleVocabulary);
  Rule := WebUIJSONBodyRule();
  Rule.MaxBodyBytes := csWebUIMaxNetworkBodyBytes;
  Rule.TooLargeText := Format('The layer list is larger than %d KiB. Send a' +
    ' network of at most %d layers.', [csWebUIMaxNetworkBodyBytes div 1024,
    csWebUIMaxNetworkLayers]);
  Handler.AddRoute('POST', csWebUINetworkCheckPath, @HandleCheck, Rule);
end;

procedure TWebUINetworksFeature.HandleVocabulary(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Reply: TJSONObject;
begin
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  Reply := NetworkVocabularyJSON();
  Reply.Add('now_ms', TJSONInt64Number.Create(WebUIUnixMs()));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUINetworksFeature.HandleCheck(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
const
  csCheckFields: array[0..4] of string = ('layers', 'dataset', 'categories',
    'input_width', 'input_height');
  // {"layers": [{"kind": ...}]}: nothing in a request nests deeper.
  csCheckDepth = 3;
var
  RequestObject: TJSONObject;
  Node, CategoriesNode: TJSONData;
  Dataset: TWebUIDataset;
  Specs: TWebUILayerSpecArray;
  Error: TWebUINetworkError;
  Network: TJSONObject;
  FieldName: string;
  CategoryCount, InputWidth, InputHeight: integer;
begin
  Error := Default(TWebUINetworkError);
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  if not IsJSONNestingWithin(ARequest.Content, csCheckDepth) then
  begin
    SendError(AResponse, 400, Format('The request nests deeper than %d levels:' +
      ' a layer''s settings are plain numbers and words.', [csCheckDepth]),
      'too_deep');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, csCheckFields);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [WebUIOneLineStart(FieldName, 40)]), 'unknown_field');
      exit;
    end;
    CategoryCount := csWebUINetworkDefaultCategories;
    Dataset := Default(TWebUIDataset);
    Node := FindRequestValue(RequestObject, 'dataset');
    CategoriesNode := FindRequestValue(RequestObject, 'categories');
    if Node <> nil then
    begin
      if not (Node is TJSONString) or not FDatasets.Find(Node.AsString,
        Dataset) then
      begin
        SendError(AResponse, 404, 'There is no such dataset; it may have been' +
          ' deleted. Reload the page, then choose a dataset.',
          'dataset_not_found');
        exit;
      end;
      CategoryCount := Length(Dataset.Categories);
    end
    else if CategoriesNode <> nil then
    begin
      if not IsWebUINumberIn(CategoriesNode, 2, csWebUIMaxDatasetCategories,
        true) then
      begin
        SendError(AResponse, 400, Format('"categories" must be a whole number' +
          ' from 2 to %d.', [csWebUIMaxDatasetCategories]),
          'categories_out_of_range');
        exit;
      end;
      CategoryCount := Round(CategoriesNode.AsFloat);
    end;
    if not ReadClassifierInputSize(RequestObject, Dataset.Resolution,
      InputWidth, InputHeight, Error) then
    begin
      SendError(AResponse, 400, Error.Text, Error.Code);
      exit;
    end;
    Node := RequestObject.Find('layers');
    if Node = nil then Specs := ReadyMadeLayerSpecs()
    else if not ReadNetworkLayers(Node, Specs, Error) and
      (Error.Code = 'layers_invalid') then
    begin
      SendError(AResponse, 400, Error.Text, Error.Code);
      exit;
    end;
  finally
    RequestObject.Free;
  end;
  if Error.Code <> '' then
    // A list the page can show: nothing is built, the first error says why.
    Network := NetworkReplyJSON(CategoryCount, InputWidth, InputHeight,
      TJSONArray.Create, Error, 0, 0)
  else
  begin
    Network := CheckClassifierNetwork(Specs, CategoryCount, InputWidth, InputHeight);
    if Network = nil then
    begin
      SendError(AResponse, 429, NetworkChecksBusyText(), 'network_check_busy');
      exit;
    end;
  end;
  SendJSONWithTime(AResponse, 200, 'network', Network);
end;

initialization
  NetworkCheckSlots := TWebUIBodySlots.Create(csWebUIMaxNetworkChecks);

finalization
  NetworkCheckSlots.Free;

end.
