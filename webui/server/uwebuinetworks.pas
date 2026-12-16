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
//   POST /api/networks/check   {"layers": [...], "dataset"? | "categories"?}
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
// Adds to the empty NN the input layer, Specs and the category layer of
// CategoryCount outputs; Report (nil: none) gets each layer's size and weights.
function BuildClassifierNetwork(NN: TNNet; const Specs: TWebUILayerSpecArray;
  CategoryCount: integer; Report: TJSONArray;
  out Error: TWebUINetworkError): boolean;
// Builds Specs in a TNNet of its own, then frees it; nil (busy) when
// csWebUIMaxNetworkChecks builds run already. Owned by the caller.
function CheckClassifierNetwork(const Specs: TWebUILayerSpecArray;
  CategoryCount: integer): TJSONObject;
// The 429 network_check_busy sentence of CheckClassifierNetwork's nil.
function NetworkChecksBusyText(): string;
// The list as the training record and starting stacks give it: every setting.
function LayerSpecsJSON(const Specs: TWebUILayerSpecArray): TJSONArray;
// THistoricalNets.AddSimpleImageClassifier's layers between its input and its
// category layer, in the list's words.
function ReadyMadeLayerSpecs(): TWebUILayerSpecArray;
// The GET /api/networks reply without now_ms.
function NetworkVocabularyJSON(): TJSONObject;

implementation

uses
  StrUtils, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiclassifiers,
  neuralchathttp;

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

// 1234567 as "1,234,567".
function GroupedNumberText(Value: int64): string;
var
  Settings: TFormatSettings;
begin
  Settings := DefaultFormatSettings;
  Settings.ThousandSeparator := ',';
  Result := FormatFloat('#,##0', Value, Settings);
end;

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

// {"position", "kind", "output": {"width", "height", "depth"}, "weights"}.
function LayerReportJSON(Position: integer; const KindId: string;
  Layer: TNNetLayer; Weights: int64): TJSONObject;
begin
  Result := TJSONObject.Create(['position', Position, 'kind', KindId,
    'output', TJSONObject.Create(['width', Layer.Output.SizeX, 'height',
    Layer.Output.SizeY, 'depth', Layer.Output.Depth])]);
  Result.Add('weights', TJSONInt64Number.Create(Weights));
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
      [LayerWords(Position, LayerCount, Kind), GroupedNumberText(LayerWeights),
      GroupedNumberText(Prior + LayerWeights), GroupedNumberText(
      csWebUIMaxNetworkWeights)]), Error);
end;

// The ceiling of Size / Divisor.
function CeilDiv(Size, Divisor: int64): int64;
begin
  Result := (Size + Divisor - 1) div Divisor;
end;

// Checks Spec against the real output of Prev before the layer is made, and
// adds an upper bound of the values it will hold to HeldValues.
function IsLayerAllowed(const Spec: TWebUILayerSpec; Prev: TNNetLayer;
  Position, LayerCount: integer; PriorWeights: int64; var HeldValues: int64;
  out Error: TWebUINetworkError): boolean;
var
  Words: string;
  InputX, InputY, InputDepth, Window, Padding, Stride: int64;
  Weights, Values, OutputX, OutputY, LayerValues: int64;
begin
  Result := true;
  Words := LayerWords(Position, LayerCount, Spec.Kind);
  InputX := Prev.Output.SizeX;
  InputY := Prev.Output.SizeY;
  InputDepth := Prev.Output.Depth;
  case Spec.Kind of
    wlkConvolution, wlkMaxPool, wlkAveragePool:
      begin
        if Spec.Kind = wlkConvolution then
        begin
          Window := Spec.Values[wlsFilterSize];
          Padding := Spec.Values[wlsPadding];
        end
        else
        begin
          Window := Spec.Values[wlsPoolSize];
          Padding := 0;
        end;
        // The library would build it (a pool rounds up), but it would not do
        // its work: refused as a useless layer.
        if (Window > InputX + 2 * Padding) or (Window > InputY + 2 * Padding) then
          Exit(SetError(Position, 'picture_too_small', Format('%s: the picture' +
            ' reaching it is %d x %d, smaller than its size %d, so it would not' +
            ' do its work. Remove it, make its size smaller, or keep more of' +
            ' the picture in the layers before it.', [Words, InputX, InputY,
            Window]), Error));
        if Spec.Kind = wlkConvolution then
        begin
          Weights := int64(Spec.Values[wlsFilters]) * Window * Window *
            InputDepth;
          if not IsWithinWeights(Position, LayerCount, Spec.Kind, PriorWeights,
            Weights, Error) then Exit(false);
          Values := (InputX + 2 * Padding) * (InputY + 2 * Padding) *
            (Window * Window * InputDepth + Spec.Values[wlsFilters]);
          if Values > csWebUIMaxLayerValues then
            Exit(SetError(Position, 'layer_too_large', Format('%s: it would work' +
              ' on %s values at once; the limit is %s. Use fewer filters or a' +
              ' smaller filter size, or make the picture smaller before it.',
              [Words, GroupedNumberText(Values), GroupedNumberText(
              csWebUIMaxLayerValues)]), Error));
        end;
      end;
    wlkFullyConnected:
      Result := IsWithinWeights(Position, LayerCount, Spec.Kind, PriorWeights,
        int64(Spec.Values[wlsUnits]) * Prev.Output.Size, Error);
  end;
  if not Result then exit;
  // Upper bounds from the settings and the real input; the sizes shown come
  // from the built layer.
  case Spec.Kind of
    wlkConvolution:
      begin
        Window := Spec.Values[wlsFilterSize];
        Padding := Spec.Values[wlsPadding];
        Stride := Spec.Values[wlsStride];
        OutputX := CeilDiv(InputX + 2 * Padding, Stride);
        OutputY := CeilDiv(InputY + 2 * Padding, Stride);
        LayerValues := OutputX * OutputY * Spec.Values[wlsFilters];
        // A pointwise convolution reads its input as it is.
        if (Window > 1) or (Padding > 0) or (Stride > 1) then
          Inc(LayerValues, OutputX * OutputY * Window * Window * InputDepth +
            (InputX + 2 * Padding) * (InputY + 2 * Padding) * InputDepth);
      end;
    wlkMaxPool, wlkAveragePool:
      LayerValues := CeilDiv(InputX, Spec.Values[wlsPoolSize]) *
        CeilDiv(InputY, Spec.Values[wlsPoolSize]) * InputDepth;
    wlkDropout: LayerValues := 2 * InputX * InputY * InputDepth;   // the mask
    wlkFullyConnected: LayerValues := Spec.Values[wlsUnits];
  else
    LayerValues := InputX * InputY * InputDepth;
  end;
  if HeldValues + LayerValues > csWebUIMaxNetworkValues then
    Exit(SetError(Position, 'network_too_large', Format('%s: it would bring' +
      ' the values the network holds to %s; the limit is %s. Use fewer' +
      ' filters or layers, or make the picture smaller earlier (a pool or a' +
      ' stride).', [Words, GroupedNumberText(HeldValues + LayerValues),
      GroupedNumberText(csWebUIMaxNetworkValues)]), Error));
  Inc(HeldValues, LayerValues);
end;

function BuildClassifierNetwork(NN: TNNet; const Specs: TWebUILayerSpecArray;
  CategoryCount: integer; Report: TJSONArray;
  out Error: TWebUINetworkError): boolean;
var
  Layer: TNNetLayer;
  LayerPos, LayerCount: integer;
  TotalWeights, Weights, HeldValues: int64;
  Words: string;
begin
  Error := Default(TWebUINetworkError);
  Error.Position := -1;
  LayerCount := Length(Specs);
  if LayerCount > csWebUIMaxNetworkLayers then
    Exit(SetError(-1, 'too_many_layers', Format('The network has %d layers;' +
      ' the limit is %d. Remove some layers.', [LayerCount,
      csWebUIMaxNetworkLayers]), Error));
  LayerPos := 0;
  Words := 'The input layer';
  try
    Layer := AddOwnedLayer(NN, TNNetInput.Create(csWebUIClassifierInputSide,
      csWebUIClassifierInputSide, 3));
    if Report <> nil then
      Report.Add(LayerReportJSON(0, 'input', Layer, 0));
    TotalWeights := 0;
    HeldValues := Layer.Output.Size;
    for LayerPos := 1 to LayerCount do
    begin
      Words := LayerWords(LayerPos, LayerCount, Specs[LayerPos - 1].Kind);
      if not IsLayerAllowed(Specs[LayerPos - 1], NN.GetLastLayer(), LayerPos,
        LayerCount, TotalWeights, HeldValues, Error) then Exit(false);
      Layer := AddOwnedLayer(NN, CreateLibraryLayer(Specs[LayerPos - 1]));
      if Layer.Output.Size < 1 then
        Exit(SetError(LayerPos, 'picture_too_small', Words + ': no picture is' +
          ' left after it. Remove it, or keep more of the picture in the layers' +
          ' before it.', Error));
      Weights := Layer.CountWeights();
      Inc(TotalWeights, Weights);
      if Report <> nil then
        Report.Add(LayerReportJSON(LayerPos, csWebUILayerKindIds[
          Specs[LayerPos - 1].Kind], Layer, Weights));
    end;
    LayerPos := LayerCount + 1;
    Words := 'The class layer';
    Weights := int64(CategoryCount) * NN.GetLastLayer().Output.Size;
    if not IsWithinWeights(LayerPos, LayerCount, wlkFullyConnected,
      TotalWeights, Weights, Error) then Exit(false);
    // As THistoricalNets.AddSimpleImageClassifier ends.
    Layer := AddOwnedLayer(NN, TNNetFullConnectLinear.Create(CategoryCount));
    Weights := Layer.CountWeights();
    AddOwnedLayer(NN, TNNetSoftMax.Create({SkipBackpropDerivative=}1));
    if Report <> nil then
      Report.Add(LayerReportJSON(LayerPos, 'categories', NN.GetLastLayer(),
        Weights));
    Result := true;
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

// The "network" object of a check's reply; takes Report (the built layers).
function NetworkReplyJSON(CategoryCount: integer; Report: TJSONArray;
  const Error: TWebUINetworkError; CheckMs: int64): TJSONObject;
var
  ErrorObject: TJSONObject;
  TotalWeights: int64;
  ItemPos: integer;
begin
  TotalWeights := 0;
  for ItemPos := 0 to Report.Count - 1 do
    Inc(TotalWeights, Report.Objects[ItemPos].Int64s['weights']);
  Result := TJSONObject.Create(['is_valid', Error.Code = '', 'categories',
    CategoryCount, 'layers', Report]);
  Result.Add('total_weights', TJSONInt64Number.Create(TotalWeights));
  if Error.Code = '' then Result.Add('error', TJSONNull.Create)
  else
  begin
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
var
  NN: TNNet;
  Report: TJSONArray;
  Error: TWebUINetworkError;
  StartTick: QWord;
begin
  if not NetworkCheckSlots.TryEnter() then Exit(nil);
  Report := TJSONArray.Create;
  try
    StartTick := GetTickCount64();
    NN := TNNet.Create();
    try
      BuildClassifierNetwork(NN, Specs, CategoryCount, Report, Error);
    finally
      NN.Free;
    end;
    Result := NetworkReplyJSON(CategoryCount, Report, Error, GetTickCount64() -
      StartTick);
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

// A spec of Kind with Setting at Value (no setting: Kind's own only).
function OneSettingSpec(Kind: TWebUILayerKind; Setting: TWebUILayerSetting;
  Value: integer): TWebUILayerSpec;
begin
  Result := Default(TWebUILayerSpec);
  Result.Kind := Kind;
  Result.Values[Setting] := Value;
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
  csCheckFields: array[0..2] of string = ('layers', 'dataset', 'categories');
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
  CategoryCount: integer;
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
    if not ReadNetworkLayers(FindRequestValue(RequestObject, 'layers'), Specs,
      Error) and (Error.Code = 'layers_invalid') then
    begin
      SendError(AResponse, 400, Error.Text, Error.Code);
      exit;
    end;
  finally
    RequestObject.Free;
  end;
  if Error.Code <> '' then
    // A list the page can show: nothing is built, the first error says why.
    Network := NetworkReplyJSON(CategoryCount, TJSONArray.Create, Error, 0)
  else
  begin
    Network := CheckClassifierNetwork(Specs, CategoryCount);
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
