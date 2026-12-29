unit examplenet;
(*
examplenet: writes a small trained network into an example's page, where examplenet.js runs it. README.md shows how.

After a change to examplenet.js, run this in this folder and build the examples again (lazbuild -B or fpc -B):
  fpcres -of res -o examplenet.res examplenet.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses neuralnetwork;

// The layers after the input layer as JSON for exampleNet.load. Raises an exception for a network that examplenet.js cannot run.
function JsonNet(NN: TNNet): string;

implementation

{$R examplenet.res}

uses SysUtils, examplepage;

function ActivationName(Layer: TNNetLayer): string;
begin
  if Layer.ClassType = TNNetFullConnect then Result := 'tanh'
  else if Layer.ClassType = TNNetFullConnectReLU then Result := 'relu'
  else if Layer.ClassType = TNNetFullConnectLinear then Result := 'linear'
  else raise Exception.Create('examplenet.js cannot run a ' + Layer.ClassName);
end;

function JsonLayer(Layer, LayerBefore: TNNetLayer): string;
var
  Activation: string;
  Values: array of single;
  Neuron: TNNetNeuron;
  n, i, Inputs: integer;
begin
  Activation := ActivationName(Layer);
  Inputs := LayerBefore.Output.Size;
  // Also stops quantized layers, which have no weights in their neurons.
  if (Layer.PrevLayer <> LayerBefore) or (Layer.Neurons[0].Weights.Size <> Inputs) then
    raise Exception.Create('examplenet.js runs only a plain stack of layers with their weights');
  SetLength(Values, Layer.Neurons.Count * (Inputs + 1));
  for n := 0 to Layer.Neurons.Count - 1 do
  begin
    Neuron := Layer.Neurons[n];
    for i := 0 to Inputs - 1 do Values[n * (Inputs + 1) + i] := Neuron.Weights.FData[i];
    Values[n * (Inputs + 1) + Inputs] := Neuron.BiasWeight;
  end;
  Result := '{"activation":' + JsonText(Activation) + ',"inputs":' + IntToStr(Inputs) +
    ',"outputs":' + IntToStr(Layer.Neurons.Count) + ',"weights":' + JsonSingles(Values) + '}';
end;

function JsonNet(NN: TNNet): string;
var i: integer; List: string;
begin
  List := '';
  for i := 1 to NN.GetLastLayerIdx() do AddItem(List, JsonLayer(NN.Layers[i], NN.Layers[i - 1]));
  Result := '[' + List + ']';
end;

end.
