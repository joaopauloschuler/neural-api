program ThreeHundredPendulums;
(*
ThreeHundredPendulums: 300 double pendulums start almost alike and soon swing in full chaos. Then one small network runs
the two weak motors of every one of them and brings all 300 to stand upright, one line on top of the other.

- The pendulum: two weightless arms of 1 m with 1 kg at each end, on one pivot. No friction. A motor in the shoulder and one
  in the elbow, with 1/4 and 1/3 of the torque that would hold the arms out straight.
- The network: sine and cosine of both angles and the two speeds in, two layers of 24 tanh units, two torques out: 818 weights.
  Each pendulum is one point of a picture and the layers are 1x1 convolutions, so one Compute() steers all of them.
- The training: an evolution strategy (Salimans et al. 2017). 40 random changes of the weights are tried forwards and
  backwards, ranked, and averaged into one step for Adam. No gradient goes through the pendulum.

Usage: ThreeHundredPendulums [SEED [GENERATIONS]]      (1 and 500)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R crowdview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, pendulumcrowd, examplepage, examplenet;

// The network for one pendulum, as fully connected layers: the page runs it for each of them.
function JsonBrain(const G: TGenome): string;
var NN: TNNet;
begin
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(INPUTS));
  NN.AddLayer(TNNetFullConnect.Create(HIDDEN));
  NN.AddLayer(TNNetFullConnect.Create(HIDDEN));
  NN.AddLayer(TNNetFullConnect.Create(OUTPUTS));
  LoadWeights(NN, G);
  Result := JsonNet(NN);
  NN.Free;
end;

function PageData(const G: TGenome; const Standing: TStanding): string;
begin
  Result := '{"net":' + JsonBrain(G) + ',"weights":' + IntToStr(WEIGHTS) + ',"crowd":' + IntToStr(FAN) +
    ',"tested":' + IntToStr(FANS * FAN) + ',"testSeconds":' + IntToStr(SECONDS) + ',"trained":' + IntToStr(Standing.Trained) +
    ',"untrained":' + IntToStr(Standing.Untrained) + ',"motorsOff":' + IntToStr(Standing.MotorsOff) + '}';
end;

var
  Training: TTraining;
  Standing: TStanding;
  Untrained: TGenome;
  Fan: TCrowd;
  Drift: double;
  Seed: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  FreeFan(Fan, 3 * Pi / 180, Drift);
  WriteLn('seed ', Seed, ', ', WEIGHTS, ' weights; 12 s of free chaos change the energy by ', Drift:0:9, ' of ', Energy(Fan[0]):0:2, ' J');
  Training := TTraining.Create(Seed);
  Untrained := Training.Best;
  Training.Run(StrToIntDef(ParamStr(2), 500), nil);
  WriteLn;
  Standing := Test(Untrained, Training.Best);
  SavePage('ThreeHundredPendulums.html', PageText('300 wild pendulums, one tiny brain', 'crowdView', PageData(Training.Best, Standing), 'exampleNet'));
  Training.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
