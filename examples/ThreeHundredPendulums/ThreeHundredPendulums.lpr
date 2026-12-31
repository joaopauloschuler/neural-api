program ThreeHundredPendulums;
(*
ThreeHundredPendulums: can weak motors make 300 wild pendulums stand upright?

A pendulum with a shoulder and an elbow falls over as soon as it stands upright, and its two motors are too weak to lift its
arms. 300 of them that start almost alike swing completely differently after a few seconds. Then one small network looks at each
pendulum 60 times a second, moves its motors, swings it up and keeps it upright.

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

const
  TITLE = 'Can weak motors make 300 wild pendulums stand upright?';
  PROBLEM = 'A pendulum with a shoulder and an elbow falls over as soon as it stands upright, and its two motors are too weak to lift its arms. ' +
    'And if 300 such pendulums start almost alike, each swings differently after a few seconds, so the same movements cannot help all of them.';
  TASK = 'The task: all 300 shall stand upright.';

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
  Result := '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"task":' + JsonText(TASK) + ',"net":' + JsonBrain(G) +
    ',"crowd":' + IntToStr(GROUP_SIZE) + ',"tested":' + IntToStr(GROUPS * GROUP_SIZE) + ',"testSeconds":' + IntToStr(SECONDS) +
    ',"trained":' + IntToStr(Standing.Trained) + ',"untrained":' + IntToStr(Standing.Untrained) + ',"motorsOff":' + IntToStr(Standing.MotorsOff) + '}';
end;

procedure SayWhatFollows(const Standing: TStanding);
const TESTED = GROUPS * GROUP_SIZE;
begin
  WriteLn;
  WriteLn('What follows');
  if Standing.Trained = TESTED then
  begin
    Say('  ', Format('All %d pendulums stand upright, the last one after %.1f s. The motors are too weak to lift the arms, but they can swing them up.',
      [TESTED, Standing.LastSeconds]));
    Say('  ', 'One small network is enough for all of them. It has no plan for the whole group: it looks at each pendulum and answers what this one does.');
  end
  else if Standing.Trained > 0 then
  begin
    Say('  ', Format('%d of %d pendulums stand upright at the end. The others still swing, or fell again.', [Standing.Trained, TESTED]));
    if 2 * Standing.Trained > TESTED then
      Say('  ', 'So one small network is enough for most of them. It has no plan for the whole group: it looks at each pendulum and answers what this one does.');
  end
  else Say('  ', 'No pendulum stands upright at the end. This network did not learn it.');
  WriteLn;
  if Standing.Trained > 0 then WriteLn('Now push the pendulums yourself.') else WriteLn('Now watch the pendulums yourself.');
end;

var
  Training: TTraining;
  Standing: TStanding;
  Untrained: TGenome;
  Generations: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Generations := StrToIntDef(ParamStr(2), 500);
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  Say('  ', TASK);
  WriteLn;
  WriteLn('The practice (up to 25 minutes)');
  Say('  ', 'A small neural network moves the motors. 60 times a second it looks at the angles and speeds of a pendulum, and answers what this one does.');
  Say('  ', 'It learns by trial and error: small random changes make new versions, and it moves towards those that bring the pendulums nearer to standing still and upright. ' +
    'At first the pendulums start near upright, later they swing wildly.');
  if ParamCount < 2 then Say('  ', 'For a quick look start the program with 1 100: a fifth of the practice, but then few pendulums stand, if any.');
  WriteLn('  ', Generations * 2 * PAIRS * CLASS_SIZE, ' attempts of a few seconds. The practice is finished after 50 dots:');
  Write('  ');
  Training := TTraining.Create(StrToIntDef(ParamStr(1), 1));
  Untrained := Training.Best;
  Training.Run(Generations, nil);
  WriteLn(' done.');
  WriteLn;
  WriteLn('The test (some minutes)');
  Say('  ', Format('%d new pendulums, in %d groups of %d. The pendulums of a group start within half a degree of each other and swing for %d s with the motors off. ' +
    'Then the network moves the motors for %d s.', [GROUPS * GROUP_SIZE, GROUPS, GROUP_SIZE, FREE_SECONDS, SECONDS]));
  Say('  ', Format('How many stand upright and stay so until the end? (100 %% is best. Upright: both arms are within %.0f degrees of vertical.)', [pendulumcrowd.STANDING * 180 / Pi]));
  WriteLn;
  Standing := Test(Untrained, Training.Best);
  SayWhatFollows(Standing);
  SavePage('ThreeHundredPendulums.html', PageText(TITLE, 'crowdView', PageData(Training.Best, Standing), 'exampleNet'));
  Training.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
