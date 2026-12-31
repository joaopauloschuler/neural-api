unit examplenet;
(*
examplenet: writes a small trained network into an example's page, where examplenet.js runs it. README.md shows how.

After a change to examplenet.js, run this in this folder and build the examples again (lazbuild -B or fpc -B):
  fpcres -of res -o examplenet.res examplenet.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses neuralnetwork, neuralvolume;

// The layers after the input layer as JSON for exampleNet.load. Raises an exception for a network that examplenet.js cannot run.
// IsCompact stores a weight in one byte instead of four: a whole number, from -127 to 127, of steps that each neuron has for itself.
function JsonNet(NN: TNNet; IsCompact: boolean = false): string;
// For an example that computes a layer of its own in JavaScript: {"weights":...,"steps":...}, each neuron with its bias at the end.
// Every neuron must have Inputs weights. exampleNet.fromSteps turns it into a Float32Array.
function JsonLayerWeights(Layer: TNNetLayer; Inputs: integer): string;

implementation

{$R examplenet.res}

uses SysUtils, Math, examplepage;

type
  TSettings = class(TNNetLayer) end;     // opens FStruct, which has the padding and the stride

function ActivationName(Layer: TNNetLayer): string;
begin
  if (Layer.ClassType = TNNetFullConnect) or (Layer.ClassType = TNNetConvolution) then Result := 'tanh'
  else if (Layer.ClassType = TNNetFullConnectReLU) or (Layer.ClassType = TNNetConvolutionReLU) then Result := 'relu'
  else if (Layer.ClassType = TNNetFullConnectLinear) or (Layer.ClassType = TNNetConvolutionLinear) then Result := 'linear'
  else raise Exception.Create('examplenet.js cannot run a ' + Layer.ClassName);
end;

// Each run of Count values becomes Count bytes and the size of its step.
function JsonCompact(const Values: array of single; Count: integer): string;
var
  Bytes: string;
  Steps: array of single;
  i: integer;
begin
  SetLength(Bytes, Length(Values));
  SetLength(Steps, Length(Values) div Count);
  for i := 0 to High(Values) do Steps[i div Count] := Max(Steps[i div Count], Abs(Values[i]) / 127);
  for i := 0 to High(Values) do
    if Steps[i div Count] > 0 then Bytes[i + 1] := Chr(Round(Values[i] / Steps[i div Count]) and 255) else Bytes[i + 1] := #0;
  Result := JsonBytes(Bytes) + ',"steps":' + JsonSingles(Steps);
end;

// The weights of each neuron with its bias at the end.
function JsonWeights(Layer: TNNetLayer; Inputs: integer; IsCompact: boolean): string;
var
  Values: array of single;
  Neuron: TNNetNeuron;
  n, i: integer;
begin
  // Also stops quantized layers, which have no weights in their neurons.
  if Layer.Neurons[0].Weights.Size <> Inputs then
    raise Exception.Create('examplenet.js runs only layers with their own plain weights');
  SetLength(Values, Layer.Neurons.Count * (Inputs + 1));
  for n := 0 to Layer.Neurons.Count - 1 do
  begin
    Neuron := Layer.Neurons[n];
    for i := 0 to Inputs - 1 do Values[n * (Inputs + 1) + i] := Neuron.Weights.FData[i];
    Values[n * (Inputs + 1) + Inputs] := Neuron.BiasWeight;
  end;
  if IsCompact then Result := JsonCompact(Values, Inputs + 1) else Result := JsonSingles(Values);
end;

function JsonLayerWeights(Layer: TNNetLayer; Inputs: integer): string;
begin
  Result := '{"weights":' + JsonWeights(Layer, Inputs, {IsCompact=}true) + '}';
end;

function JsonConvolution(Layer: TNNetConvolution; Before: TNNetVolume; IsCompact: boolean): string;
var Size, Padding, Stride: integer;
begin
  Size := Layer.FeatureSizeX; Padding := TSettings(Layer).FStruct[2]; Stride := TSettings(Layer).FStruct[3];
  if (Layer.FeatureSizeY <> Size) or (Layer.PaddingY <> Padding) or (Layer.DilationX <> 1) or (Layer.DilationY <> 1) then
    raise Exception.Create('examplenet.js runs only square convolutions without dilation');
  Result := Format('"kind":"convolution","width":%d,"height":%d,"depth":%d,"size":%d,"padding":%d,"stride":%d,"weights":%s',
    [Before.SizeX, Before.SizeY, Before.Depth, Size, Padding, Stride, JsonWeights(Layer, Size * Size * Before.Depth, IsCompact)]);
end;

function JsonMaxPool(Layer: TNNetLayer; Before: TNNetVolume): string;
var Size: integer;
begin
  Size := TSettings(Layer).FStruct[0];
  if (TSettings(Layer).FStruct[1] <> Size) or (TSettings(Layer).FStruct[2] <> 0) then
    raise Exception.Create('examplenet.js runs only a max pool without padding and with a stride of its size');
  Result := Format('"kind":"maxpool","width":%d,"height":%d,"depth":%d,"size":%d', [Before.SizeX, Before.SizeY, Before.Depth, Size]);
end;

function JsonLayer(Layer, LayerBefore: TNNetLayer; IsCompact: boolean): string;
var Before: TNNetVolume;
begin
  Before := LayerBefore.Output;
  if Layer.PrevLayer <> LayerBefore then raise Exception.Create('examplenet.js runs only a plain stack of layers');
  if Layer.ClassType = TNNetSoftMax then Result := '"kind":"softmax"'
  else if Layer.ClassType = TNNetMaxPool then Result := JsonMaxPool(Layer, Before)
  else
  begin
    Result := '"activation":' + JsonText(ActivationName(Layer)) + ',';
    if Layer is TNNetConvolution then Result := Result + JsonConvolution(TNNetConvolution(Layer), Before, IsCompact)
    else Result := Result + '"kind":"dense","inputs":' + IntToStr(Before.Size) + ',"weights":' + JsonWeights(Layer, Before.Size, IsCompact);
  end;
  Result := '{' + Result + ',"outputs":' + IntToStr(Layer.Output.Size) + '}';
end;

function JsonNet(NN: TNNet; IsCompact: boolean = false): string;
var i: integer; List: string;
begin
  List := '';
  for i := 1 to NN.GetLastLayerIdx() do AddItem(List, JsonLayer(NN.Layers[i], NN.Layers[i - 1], IsCompact));
  Result := '[' + List + ']';
end;

end.
