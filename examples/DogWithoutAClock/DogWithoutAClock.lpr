program DogWithoutAClock;
(*
How does your dog know when you come home? He wants to meet you at the door, but he has no clock. If he waits there all day, he gets no sleep. If he sleeps on, he misses you.

A small network plays the dog. It gets four numbers: your smell, coffee, the neighbour's soup and the daylight. It gets points when you come and it is at the door, and loses points for
waiting there. By itself it finds out that one of the four works as a clock: your smell, which fades while you are away. It goes to the door when little of it is left.

Then two things are new, and both show what the dog has learned:
- Your T-shirt lies on the sofa from noon on: the smell is strong again, and he misses you.
- You stay away for days: the smell is weaker than ever. To him that means that you come soon, and he waits at the door all the time.

- The days: you leave at 8:00 and come back at about 17:00, on 15 % of the days up to three hours later. A choice every five minutes, sofa or door.
- The points: 10 when you come and he is at the door; every five minutes at the door cost 0.4. His choice does not change when you come, so there is
  nothing to look ahead for, and the value of a place is the points of the moment.
- The network: 4 numbers -> 24 tanh units -> what the sofa and the door are worth now.
- The learning: Adam on the squared error, only for the place he has chosen, from the last 220 days.
- The comparison: a second dog, who cannot smell you.

Usage: DogWithoutAClock [SEED]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R dogview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TICK = 1 / 12;                   // hours; one choice
  SENSES = 4; HIDDEN = 24;         // your smell, coffee, soup, light
  FADES = 4.0; COFFEE = 1.5;       // hours after which 37 % of a smell is left
  PAYS = 10; COST = 0.4;
  DAYS = 1000;                     // of practice; after every ten he learns
  STEPS = 200; BATCH = 256; RATE = 0.002;
  KEPT = 24000;                    // the moments he learns from
  NEW_DAYS = 1000;                 // for every number of the table
  SHIRT_SMELL = 0.6;               // of your T-shirt when it comes to the sofa
  SHIRT_AT = 4;                    // hours after you left: noon
  TITLE = 'How does your dog know when you come home?';
  PROBLEM = 'Your dog wants to meet you at the door, but he has no clock. If he waits there all day, he gets no sleep. If he sleeps on, he misses you.';

type
  TPlace = (pSofa, pDoor);
  TSmells = array[0..SENSES - 1] of single;
  TDay = record Yours, Coffee, Soup, SoupAt, Light, Cloud, Comes, Shirt: double; Blinds: boolean; end;       // Comes: hours after you left

  TScore = record AtDoor: integer; Hours: double; end;             // days on which he was at the door when you came; hours there on a day
  TAwayDays = array[0..3] of double;                              // percent of the 24 hours that he spends at the door
  TDiary = array[0..18] of record Stars, Place: string; end;       // every half hour

  TDog = class
  private
    FNet: TNNet;
    FIn, FWant: TNNetVolume;
    FThen: array[0..KEPT - 1] of record Smells: TSmells; Place: TPlace; Pay: single; end;
    FKnown: integer;
    procedure Learn();
  public
    HasNose: boolean;
    constructor Create();
    destructor Destroy(); override;
    function Sense(const Day: TDay; T: double): TSmells;
    procedure Compute(const S: TSmells; out Sofa, Door: single);
    function Choose(const S: TSmells): TPlace;
    procedure Practise();
  end;

function Gauss(): double;
begin
  Result := Sqrt(-2 * Ln(1 - Random)) * Cos(2 * Pi * Random);
end;

function NewDay(): TDay;
begin
  with Result do
  begin
    Yours := 0.93 + 0.14 * Random; Coffee := 0.3 + 0.7 * Random;
    if Random < 0.5 then Soup := 0.5 + 0.5 * Random else Soup := 0; SoupAt := 6 + 5 * Random;      // the neighbour cooks every second day
    Light := 8 + 8 * Random; Cloud := 0.2 + 0.8 * Random;                                         // hours of daylight, and how clear it is
    if Random < 0.85 then Comes := 9 + 0.17 * Gauss() else Comes := 9 + 3 * Random;
    Shirt := 0; Blinds := false;
  end;
end;

// ---- the dog ----------------------------------------------------------------------------------------------------------------------

constructor TDog.Create();
var i: integer;
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(SENSES));
  FNet.AddLayer(TNNetFullConnect.Create(HIDDEN));               // hyperbolic tangent
  FNet.AddLayer(TNNetFullConnectLinear.Create(2));
  FNet.SetLearningRate(RATE, 0); FNet.SetL2Decay(0); FNet.SetBatchUpdate(true);
  for i := 1 to 2 do FNet.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  FNet.ClearDeltas();
  FIn := TNNetVolume.Create(SENSES); FWant := TNNetVolume.Create(2); FKnown := 0; HasNose := true;
end;

destructor TDog.Destroy();
begin
  FIn.Free; FWant.Free; FNet.Free;
  inherited Destroy();
end;

// What he gets T hours after you left, each with a small error.
function TDog.Sense(const Day: TDay; T: double): TSmells;
var hour, x: double;
begin
  Result[0] := Day.Yours * Exp(-T / FADES);
  if (Day.Shirt > 0) and (T >= SHIRT_AT) then Result[0] := Result[0] + Day.Shirt * Exp(-(T - SHIRT_AT) / FADES);
  Result[0] := Result[0] * (1 + 0.02 * Gauss()) + 0.001 * Gauss();
  if not HasNose then Result[0] := 0;
  Result[1] := Day.Coffee * Exp(-T / COFFEE) + 0.03 * Gauss();
  x := T; while x > 24 do x := x - 24;
  Result[2] := Day.Soup * Exp(-Sqr(x - Day.SoupAt)) + 0.05 * Gauss();
  hour := 8 + T; while hour >= 24 do hour := hour - 24;
  Result[3] := 0.05 * Gauss();
  if (not Day.Blinds) and (Abs(hour - 13) < Day.Light / 2) then Result[3] := Result[3] + Day.Cloud * Cos((hour - 13) / Day.Light * Pi);
end;

procedure TDog.Compute(const S: TSmells; out Sofa, Door: single);
var i: integer;
begin
  for i := 0 to SENSES - 1 do FIn.FData[i] := S[i];
  FNet.Compute(FIn);
  Sofa := FNet.GetLastLayer().Output.FData[0]; Door := FNet.GetLastLayer().Output.FData[1];
end;

function TDog.Choose(const S: TSmells): TPlace;
var sofa, door: single;
begin
  Compute(S, sofa, door); if door > sofa then Result := pDoor else Result := pSofa;
end;

procedure TDog.Learn();
var i, b: integer; sofa, door: single;
begin
  for i := 1 to STEPS do
  begin
    for b := 1 to BATCH do with FThen[Random(Min(FKnown, KEPT))] do
    begin
      Compute(Smells, sofa, door);
      FWant.Copy(FNet.GetLastLayer().Output);                   // about the other place he learns nothing
      FWant.FData[Ord(Place)] := Pay;
      FNet.Backpropagate(FWant);
    end;
    FNet.CalcAdamDelta(); FNet.UpdateWeightsAdam(); FNet.ClearDeltas();
  end;
end;

procedure TDog.Practise();
var d: integer; t, tries: double; day: TDay; s: TSmells; p: TPlace;
begin
  Write('  Days done:');
  for d := 0 to DAYS - 1 do
  begin
    day := NewDay(); t := TICK; tries := Max(0.05, 1 - 2 * d / DAYS);                            // first he tries everything, later hardly anything
    repeat
      s := Sense(day, t); if Random < tries then p := TPlace(Random(2)) else p := Choose(s);
      t := t + TICK;
      with FThen[FKnown mod KEPT] do
      begin
        Smells := s; Place := p; Pay := 0;
        if p = pDoor then begin Pay := -COST; if t >= day.Comes then Pay := PAYS - COST; end;
      end;
      Inc(FKnown);
    until t >= day.Comes;
    if (d + 1) mod 10 = 0 then Learn();
    if (d + 1) mod (DAYS div 10) = 0 then begin Write(' ', d + 1); Flush(Output); end;
  end;
  WriteLn();
end;

// ---- the tests ----------------------------------------------------------------------------------------------------------------------

function Test(Dog: TDog; Blinds: boolean; Shirt: double): TScore;
var d, there, at: integer; t: double; day: TDay; p: TPlace; luck: integer;
begin
  luck := Random(MaxInt); RandSeed := 777000; there := 0; at := 0;
  for d := 1 to NEW_DAYS do
  begin
    day := NewDay(); day.Blinds := Blinds; day.Shirt := Shirt; t := TICK;
    repeat p := Dog.Choose(Dog.Sense(day, t)); at := at + Ord(p); t := t + TICK; until t >= day.Comes;
    there := there + Ord(p);
  end;
  RandSeed := luck; Result.AtDoor := there; Result.Hours := at * TICK / NEW_DAYS;
end;

function Percent(const Score: TScore): double;
begin Result := 100 * Score.AtDoor / NEW_DAYS; end;

// He is there when you come, and not because he waits for most of the day.
function IsPunctual(const Score: TScore): boolean;
begin Result := (Percent(Score) > 80) and (Score.Hours < 3); end;

procedure PrintHeads();
  procedure Head(const First, Second: string); begin WriteLn(First:50, Second:23); end;
begin Head('at the door', 'hours at the door'); Head('when you come', 'per day'); Head('(100 % is best)', '(fewer: more sleep)'); end;

procedure PrintScore(const Name: string; const Score: TScore);
begin WriteLn(Format('  %-34s%12.1f %%%23.1f', [Name, Percent(Score), Score.Hours])); end;

// You stay away for four days.
function StayAway(Dog: TDog): TAwayDays;
var d, i, at: integer; day: TDay;
begin
  day := NewDay();
  for d := 0 to 3 do begin at := 0; for i := 1 to 288 do at := at + Ord(Dog.Choose(Dog.Sense(day, 24 * d + i * TICK))); Result[d] := 100 * at / 288; end;
end;

function Diary(Dog: TDog; Shirt: double): TDiary;
var i: integer; day: TDay; s: TSmells;
begin
  day := NewDay(); day.Comes := 9; day.Shirt := Shirt;
  for i := 0 to High(Result) do
  begin
    s := Dog.Sense(day, 0.5 * i + 0.01);
    Result[i].Stars := StringOfChar('*', Max(0, Round(20 * s[0]))); if Dog.Choose(s) = pDoor then Result[i].Place := 'DOOR' else Result[i].Place := 'sofa';
  end;
end;

// Every two hours, and every half hour from 16:00 on.
procedure PrintDiaries(const Normal, Shirted: TDiary);
var i: integer;
begin
  WriteLn(); WriteLn('Two of his days'); Say('  ', 'Stars: your smell. 20 stars are about as much as when you left. You come at 17:00.'); WriteLn();
  WriteLn('         A normal day                      Your T-shirt on the sofa at noon');
  WriteLn('   time  your smell              he is at  your smell              he is at');
  for i := 0 to High(Normal) do if (i mod 4 = 0) or (i > 16) then
    WriteLn(Format('  %5s  %-24s%-10s%-24s%s', [Format('%d:%.2d', [8 + i div 2, 30 * (i mod 2)]), Normal[i].Stars, Normal[i].Place, Shirted[i].Stars, Shirted[i].Place]));
end;

function UsesSmell(const Normal, Shirted: TScore): boolean;
begin Result := (Percent(Normal) > 80) and (Percent(Shirted) < 50); end;

procedure PrintAway(const Away: TAwayDays; IsSmellDog: boolean);
begin
  WriteLn(); WriteLn('You stay away for four days'); Say('  ', Format('He is at the door for %.0f %% of the first day and night, then for %.0f %%, %.0f %% and %.0f %%.', [Away[0], Away[1], Away[2], Away[3]]));
  if (Away[3] >= 90) and IsSmellDog then
    Say('  ', 'Little smell means to him that you come soon. Now there is almost none, so he keeps waiting. In his practice you were always back by 20:00.');
end;

// What follows from the test, for the terminal and the page
function Conclusion(const Normal, Shirted: TScore): string;
begin
  if UsesSmell(Normal, Shirted) then Result := 'Your dog has no clock, but he found one: your smell, which fades while you are away. Change the smell, and you change his time.'
  else if Percent(Normal) < 50 then Result := 'This time the dog has not learned when you come: he misses you on most normal days.'
  else Result := Format('This time it is not clear that your smell is his clock: he is at the door on %.1f %% of the normal days, and on %.1f %% of the days with your T-shirt on the sofa.', [Percent(Normal), Percent(Shirted)]);
end;

// The dog and his tests for the page. NoNose: the normal days of the second dog, who cannot smell you.
function PageData(const Net: string; const Normal, Blinds, Shirted, NoNose: TScore): string;
begin
  Result := Format('{"title":%s,"problem":%s,"conclusion":%s,"usesSmell":%s,', [JsonText(TITLE), JsonText(PROBLEM), JsonText(Conclusion(Normal, Shirted)), LowerCase(BoolToStr(UsesSmell(Normal, Shirted), true))]) +
    Format('"tick":%s,"fades":%s,"coffee":%s,"shirt":%s,"shirtAt":%d,"days":%d,"pays":%d,"cost":%s,"tested":%d,"atDoor":{"normal":%d,"blinds":%d,"shirt":%d,"noNose":%d},"net":%s}',
    [JsonNumber(TICK, 12), JsonNumber(FADES, 2), JsonNumber(COFFEE, 2), JsonNumber(SHIRT_SMELL, 2), SHIRT_AT, DAYS, PAYS, JsonNumber(COST, 1), NEW_DAYS,
     Normal.AtDoor, Blinds.AtDoor, Shirted.AtDoor, NoNose.AtDoor, Net]);
end;

procedure PrintBeginning();
begin
  WriteLn(TITLE); WriteLn(); WriteLn('The problem'); Say('  ', PROBLEM);
  WriteLn(); WriteLn('Who plays the dog?');
  Say('  ', 'A small neural network. Every five minutes it chooses the sofa or the door. It gets four numbers: your smell, coffee, the neighbour''s soup and the daylight. ' +
    'You leave at 8:00 and come back at about 17:00, sometimes up to three hours later.');
  WriteLn(); WriteLn(Format('The practice: %.0n days (less than a minute)', [double(DAYS)]));
  Say('  ', Format('He gets %d points if he is at the door when you come, and loses %.1f for every five minutes there. Nobody tells him which of the four numbers matters.', [PAYS, COST]));
end;

procedure PrintFirstDog(const Normal, Blinds, Shirted: TScore);
begin
  WriteLn(); WriteLn(Format('The test: %.0n new days for each line', [double(NEW_DAYS)])); PrintHeads();
  PrintScore('A normal day', Normal); PrintScore('Your T-shirt on the sofa at noon', Shirted); PrintScore('Blinds down, no daylight', Blinds);
  if UsesSmell(Normal, Shirted) then Say('  ', 'The T-shirt makes your smell strong again: to him it is much too early.');
  if IsPunctual(Normal) and IsPunctual(Blinds) then Say('  ', 'He does not need the daylight.');
end;

procedure PrintSecondDog(const Normal, Blinds: TScore);
var text: string;
begin
  if Percent(Normal) < 50 then text := Format('He is at the door on only %.1f %% of the normal days, so he misses you on most of them.', [Percent(Normal)])
  else text := Format('He is at the door on %.1f %% of the normal days, and waits there for %.1f hours a day.', [Percent(Normal), Normal.Hours]);
  text := text + Format(' With the blinds down he is there on %.1f %% of the days, ', [Percent(Blinds)]);
  if Blinds.Hours > 4.5 then text := text + 'but he gets little sleep: he ' else text := text + 'and ';
  Say('  ', text + Format('waits at the door for %.1f hours a day.', [Blinds.Hours]));
end;

// The second dog begins with the same random numbers as the first; only his nose differs.
function NewDog(Seed: integer; HasNose: boolean): TDog;
begin
  RandSeed := Seed; Result := TDog.Create(); Result.HasNose := HasNose; Result.Practise();
end;

var Dog: TDog; Seed: integer; Net: string; Normal, Blinds, Shirted, NoNose, NoNoseBlinds: TScore; NormalDay, ShirtDay: TDiary; Away: TAwayDays;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; DefaultFormatSettings.ThousandSeparator := ',';
  Seed := StrToIntDef(ParamStr(1), 2); PrintBeginning();
  Dog := NewDog(Seed, true); Net := JsonNet(Dog.FNet);
  Normal := Test(Dog, false, 0); Blinds := Test(Dog, true, 0); Shirted := Test(Dog, false, SHIRT_SMELL); PrintFirstDog(Normal, Blinds, Shirted);
  Away := StayAway(Dog); NormalDay := Diary(Dog, 0); ShirtDay := Diary(Dog, SHIRT_SMELL); Dog.Free;
  PrintDiaries(NormalDay, ShirtDay); PrintAway(Away, UsesSmell(Normal, Shirted));

  WriteLn(); WriteLn('Is it really your smell?'); Say('  ', 'A second dog practises in the same way, but he cannot smell you.');
  Dog := NewDog(Seed, false); NoNose := Test(Dog, false, 0); NoNoseBlinds := Test(Dog, true, 0); PrintSecondDog(NoNose, NoNoseBlinds); Dog.Free;

  WriteLn(); WriteLn('What follows'); Say('  ', Conclusion(Normal, Shirted));
  WriteLn(); WriteLn('Meet the dog, and try to fool him.');
  SavePage('DogWithoutAClock.html', PageText(TITLE, 'dogView', PageData(Net, Normal, Blinds, Shirted, NoNose), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
