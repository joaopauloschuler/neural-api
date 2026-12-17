program SoftLogic;
(*
SoftLogic: manual check of the experimental soft Boolean logic layers.

Truth values are reals in (0,1): H = 0.9 is true, L = 1 - H = 0.1 is false.
  AND: a * b          (TNNetCellMulByCell)
  OR : a + b - a * b  (TNNetCellOrByCell)
  TNNetSoftLogicRegen: sigmoid with fixed points L, 0.5 and H.
  TNNetSoftLogicGuard: identity on [L, H] with soft tanh tails.

Part 1 compares each layer's backpropagated input error with a central finite
difference of the scalar f(x) = sum_i w_i * out_i and prints the maximum
absolute difference. Part 2 trains a few tiny XOR nets on L/H encoded data and
prints the four outputs. Single CPU, a few seconds.

Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

uses {$IFDEF UNIX} cthreads, {$ENDIF}
  Classes, SysUtils,
  neuralnetwork,
  neuralvolume;

const
  csH = 0.9;
  csL = 1 - csH;
  csDelta = 1e-3;

var
  // Training epochs per XOR run; the first command line argument overrides it.
  vEpochs: integer = 3000;

  // f(x) = sum_i W_i * out_i with fixed weights W.
  function WeightedOutput(NN: TNNet; W: TNNetVolume): double;
  var
    I: integer;
    Last: TNNetLayer;
  begin
    Last := NN.GetLastLayer();
    Result := 0;
    for I := 0 to Last.Output.Size - 1 do
      Result := Result + W.FData[I] * Last.Output.FData[I];
  end;

  // Max |analytic - numeric| of d f / d input over all input cells.
  function GradCheck(NN: TNNet; Input: TNNetVolume): double;
  var
    I, L: integer;
    W, X, Analytic: TNNetVolume;
    Plus, Minus, Numeric: double;
  begin
    NN.Compute(Input);
    W := TNNetVolume.Create(NN.GetLastLayer().Output);
    for I := 0 to W.Size - 1 do W.FData[I] := 0.5 + 0.25 * (I mod 3);
    // Analytic gradient at the input layer.
    for L := 0 to NN.CountLayers() - 1 do NN.Layers[L].OutputError.Fill(0);
    NN.Compute(Input);
    NN.BackpropagateFromOutputError(W);
    Analytic := TNNetVolume.Create(NN.Layers[0].OutputError);
    // Central differences.
    X := TNNetVolume.Create(Input);
    Result := 0;
    for I := 0 to Input.Size - 1 do
    begin
      X.Copy(Input);
      X.FData[I] := Input.FData[I] + csDelta;
      NN.Compute(X);
      Plus := WeightedOutput(NN, W);
      X.FData[I] := Input.FData[I] - csDelta;
      NN.Compute(X);
      Minus := WeightedOutput(NN, W);
      Numeric := (Plus - Minus) / (2 * csDelta);
      if Abs(Numeric - Analytic.FData[I]) > Result then
        Result := Abs(Numeric - Analytic.FData[I]);
    end;
    X.Free;
    Analytic.Free;
    W.Free;
  end;

  function CreateTwoSourceNet(N: integer; IsOr: boolean): TNNet;
  var
    SA, SB: TNNetLayer;
  begin
    Result := TNNet.Create();
    Result.AddLayer(TNNetInput.Create(1, 1, 2 * N).EnableErrorCollection);
    SA := Result.AddLayer(TNNetSplitChannels.Create(0, N));
    SB := Result.AddLayerAfter(TNNetSplitChannels.Create(N, N), 0);
    if IsOr
      then Result.AddLayer(TNNetCellOrByCell.Create(SA, SB))
      else Result.AddLayer(TNNetCellMulByCell.Create(SA, SB));
  end;

  function CreateOneSourceNet(N: integer; Layer: TNNetLayer): TNNet;
  begin
    Result := TNNet.Create();
    Result.AddLayer(TNNetInput.Create(1, 1, N).EnableErrorCollection);
    Result.AddLayer(Layer);
  end;

  procedure RunGradientChecks();
  const
    // a values then b values (8 pairs), some outside [0,1].
    csAB: array[0..15] of TNeuralFloat =
      (0.1, 0.9, 0.1, 0.9, 0.3, 0.5, -0.2, 1.3,
       0.1, 0.1, 0.9, 0.9, 0.7, 0.5, 0.4, 0.6);
    csX: array[0..9] of TNeuralFloat =
      (-1, 0.0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.95, 1.3, 2);
  var
    NN, NN2: TNNet;
    Input, Probe: TNNetVolume;
    I: integer;
    S: string;
  begin
    WriteLn('== Gradient check (central differences, delta = ', csDelta:0:4, ') ==');
    Input := TNNetVolume.Create(1, 1, 16);
    for I := 0 to 15 do Input.FData[I] := csAB[I];
    NN := CreateTwoSourceNet(8, false);
    WriteLn('TNNetCellMulByCell  max |diff| = ', GradCheck(NN, Input):0:7);
    NN.Free;
    NN := CreateTwoSourceNet(8, true);
    WriteLn('TNNetCellOrByCell   max |diff| = ', GradCheck(NN, Input):0:7);
    NN.Compute(Input);
    Write('  OR(a,b):');
    for I := 0 to 7 do
      Write(' ', NN.GetLastLayer().Output.FData[I]:0:4);
    WriteLn;
    NN.Free;
    Input.Free;

    Input := TNNetVolume.Create(1, 1, 10);
    for I := 0 to 9 do Input.FData[I] := csX[I];
    NN := CreateOneSourceNet(10, TNNetSoftLogicRegen.Create(csH));
    WriteLn('TNNetSoftLogicRegen max |diff| = ', GradCheck(NN, Input):0:7);
    Probe := TNNetVolume.Create(1, 1, 10);
    Probe.Fill(0.5);
    Probe.FData[0] := csL;
    Probe.FData[1] := 0.5;
    Probe.FData[2] := csH;
    NN.Compute(Probe);
    WriteLn('  regen(0.1) = ', NN.GetLastLayer().Output.FData[0]:0:7,
      '  regen(0.5) = ', NN.GetLastLayer().Output.FData[1]:0:7,
      '  regen(0.9) = ', NN.GetLastLayer().Output.FData[2]:0:7);
    NN.Free;
    NN := CreateOneSourceNet(10, TNNetSoftLogicGuard.Create(csH));
    WriteLn('TNNetSoftLogicGuard max |diff| = ', GradCheck(NN, Input):0:7);
    NN.Compute(Input);
    Write('  guard(x) for x =');
    for I := 0 to 9 do Write(' ', csX[I]:0:2);
    WriteLn;
    Write('                  ');
    for I := 0 to 9 do Write(' ', NN.GetLastLayer().Output.FData[I]:0:4);
    WriteLn;
    NN.Free;

    // Save / load keeps H (and the OR layer's sources).
    NN := TNNet.Create();
    NN.AddLayer(TNNetInput.Create(1, 1, 10));
    NN.AddLayer(TNNetSoftLogicRegen.Create(0.8));
    NN.AddLayer(TNNetSoftLogicGuard.Create(0.8));
    S := NN.SaveToString();
    NN2 := TNNet.Create();
    NN2.LoadFromString(S);
    NN.Compute(Input);
    NN2.Compute(Input);
    WriteLn('Save/load with H = 0.8: sum |out - loaded out| = ',
      NN.GetLastLayer().Output.SumDiff(NN2.GetLastLayer().Output):0:7);
    NN2.Free;
    NN2 := TNNet.Create();
    NN2.AddLayer(TNNetInput.Create(1, 1, 10));
    NN2.AddLayer(TNNetSoftLogicRegen.Create(csH));
    NN2.AddLayer(TNNetSoftLogicGuard.Create(csH));
    NN2.Compute(Input);
    WriteLn('  (for contrast, sum |out(H=0.8) - out(H=0.9)| = ',
      NN.GetLastLayer().Output.SumDiff(NN2.GetLastLayer().Output):0:7, ')');
    NN2.Free;
    NN.Free;
    NN := CreateTwoSourceNet(8, true);
    NN2 := TNNet.Create();
    NN2.LoadFromString(NN.SaveToString());
    WriteLn('Save/load OR net: last layer is ', NN2.GetLastLayer().ClassName);
    NN2.Free;
    NN.Free;
    Probe.Free;
    Input.Free;
    WriteLn;
  end;

  // Topologies: 1 = AND(FCSig(1), FCSig(1)); 2 = OR(FCSig(1), FCSig(1));
  // 3 = OR(FCSig(2), FCSig(2)) -> FCSig(1);
  // 4 = AND(FCSig(1), FCSig(1)) -> SoftLogicRegen.
  function CreateXorNet(Topology: integer): TNNet;
  var
    BA, BB: TNNetLayer;
    Width: integer;
  begin
    Result := TNNet.Create();
    Result.AddLayer(TNNetInput.Create(2));
    if Topology = 3 then Width := 2 else Width := 1;
    BA := Result.AddLayer(TNNetFullConnectSigmoid.Create(Width));
    BB := Result.AddLayerAfter(TNNetFullConnectSigmoid.Create(Width), 0);
    if Topology in [2, 3]
      then Result.AddLayer(TNNetCellOrByCell.Create(BA, BB))
      else Result.AddLayer(TNNetCellMulByCell.Create(BA, BB));
    if Topology = 3 then Result.AddLayer(TNNetFullConnectSigmoid.Create(1));
    if Topology = 4 then Result.AddLayer(TNNetSoftLogicRegen.Create(csH));
  end;

  // Returns true when all four outputs fall on the right side of 0.5.
  function TrainXor(Topology, Seed: integer; Verbose: boolean): boolean;
  var
    NN: TNNet;
    Inputs, Targets: array[0..3] of TNNetVolume;
    Epoch, I: integer;
    Y, T: TNeuralFloat;
    Ok: boolean;
  begin
    RandSeed := Seed;
    NN := CreateXorNet(Topology);
    NN.SetLearningRate(0.1, 0.9);
    NN.SetL2Decay(0.0);
    for I := 0 to 3 do
    begin
      Inputs[I] := TNNetVolume.Create(2, 1, 1);
      Targets[I] := TNNetVolume.Create(1, 1, 1);
      if (I and 1) = 1 then Inputs[I].FData[0] := csH else Inputs[I].FData[0] := csL;
      if (I and 2) = 2 then Inputs[I].FData[1] := csH else Inputs[I].FData[1] := csL;
      if ((I and 1) xor ((I shr 1) and 1)) = 1
        then Targets[I].FData[0] := csH
        else Targets[I].FData[0] := csL;
    end;
    for Epoch := 1 to vEpochs do
    begin
      NN.ClearDeltas();
      for I := 0 to 3 do
      begin
        NN.Compute(Inputs[I]);
        NN.Backpropagate(Targets[I]);
      end;
      NN.UpdateWeights();
    end;
    Result := true;
    for I := 0 to 3 do
    begin
      NN.Compute(Inputs[I]);
      Y := NN.GetLastLayer().Output.FData[0];
      T := Targets[I].FData[0];
      Ok := (Y > 0.5) = (T > 0.5);
      Result := Result and Ok;
      if Verbose then
        WriteLn('    in (', Inputs[I].FData[0]:0:1, ', ', Inputs[I].FData[1]:0:1,
          ')  target ', T:0:1, '  output ', Y:0:4, '  ', BoolToStr(Ok, 'right side', 'WRONG side'));
    end;
    for I := 0 to 3 do
    begin
      Inputs[I].Free;
      Targets[I].Free;
    end;
    NN.Free;
  end;

  procedure RunXor();
  const
    csNames: array[1..4] of string = (
      'AND(FCSig(1), FCSig(1))',
      'OR(FCSig(1), FCSig(1))',
      'OR(FCSig(2), FCSig(2)) -> FCSig(1)',
      'AND(FCSig(1), FCSig(1)) -> SoftLogicRegen');
    csSeeds = 10;
  var
    Topology, Seed, Wins: integer;
  begin
    WriteLn('== XOR with L/H encoding (', vEpochs,
      ' full-batch epochs, lr 0.1, momentum 0.9) ==');
    for Topology := 1 to 4 do
    begin
      WriteLn('Topology ', Topology, ': Input(2) -> ', csNames[Topology]);
      WriteLn('  seed 1:');
      TrainXor(Topology, 1, true);
      Wins := 0;
      for Seed := 1 to csSeeds do
        if TrainXor(Topology, Seed, false) then Inc(Wins);
      WriteLn('  solved with ', Wins, ' of ', csSeeds, ' seeds');
    end;
  end;

begin
  if ParamCount >= 1 then vEpochs := StrToInt(ParamStr(1));
  RunGradientChecks();
  RunXor();
end.
