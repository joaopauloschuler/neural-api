program DogWithoutAClock;
(*
DogWithoutAClock: how does he know when you come home? A dog sits down at the door shortly before she comes, every day. He has no clock and no memory of
the hours before. He smells her, coffee and the neighbour's soup, he sees the light in the window, and he is paid when she comes and he is at the door.
A small network finds out that one of the four is a clock: her smell, which fades all day. "When this little is left, she comes."

Then two things go wrong, and both show what he has learned:
- Somebody leaves her T-shirt on the sofa at noon: the smell is strong again, and he sleeps through her homecoming.
- She is away for days. The smell is weaker than ever. To him that means: any moment now, and he waits at the door all the time.

- The world: she leaves at 8:00 and comes back at about 17:00, on 15 % of the days up to three hours later. A choice every five minutes, sofa or door.
- The pay: 10 when she comes and he is at the door; every five minutes at the door cost 0.4. His choice does not change when she comes, so there is
  nothing to look ahead for, and the value of a place is the pay of the moment.
- The network: 4 numbers -> 24 tanh units -> what the sofa and the door are worth now.
- The learning: Adam on the squared error, only for the place he has chosen, from the last 220 days.
- The control: a dog that never had a nose for her.

Usage: DogWithoutAClock [SEED]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R dogview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TICK = 1 / 12;                   // hours; one choice
  SENSES = 4; HIDDEN = 24;         // her smell, coffee, soup, light
  FADES = 4.0; COFFEE = 1.5;       // hours after which 37 % of a smell is left
  PAYS = 10; COST = 0.4;
  DAYS = 1000;                     // of childhood; after every ten he learns
  STEPS = 200; BATCH = 256; RATE = 0.002;
  KEPT = 24000;                    // the moments he learns from
  NEW_DAYS = 1000;                 // for every number of the table
  SHIRT_SMELL = 0.6;               // of her T-shirt when it comes to the sofa

type
  TPlace = (pSofa, pDoor);
  TSmells = array[0..SENSES - 1] of single;
  TDay = record Her, Coffee, Soup, SoupAt, Light, Cloud, Comes, Shirt: double; Blinds: boolean; end;       // Comes: hours after she left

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
    procedure GrowUp();
  end;

function Gauss(): double;
begin
  Result := Sqrt(-2 * Ln(1 - Random)) * Cos(2 * Pi * Random);
end;

function NewDay(): TDay;
begin
  with Result do
  begin
    Her := 0.93 + 0.14 * Random; Coffee := 0.3 + 0.7 * Random;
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

// What he gets T hours after she left, each with a small error.
function TDog.Sense(const Day: TDay; T: double): TSmells;
var hour, x: double;
begin
  Result[0] := Day.Her * Exp(-T / FADES);
  if (Day.Shirt > 0) and (T >= 4) then Result[0] := Result[0] + Day.Shirt * Exp(-(T - 4) / FADES);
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

procedure TDog.GrowUp();
var d: integer; t, tries: double; day: TDay; s: TSmells; p: TPlace;
begin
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
  end;
end;

// ---- the tests ----------------------------------------------------------------------------------------------------------------------

// Returns on how many of the new days he was at the door when she came.
function Row(Dog: TDog; const Name: string; Blinds: boolean; Shirt: double): integer;
var d, there, at: integer; t: double; day: TDay; p: TPlace; luck: integer;
begin
  luck := Random(MaxInt); RandSeed := 777000; there := 0; at := 0;
  for d := 1 to NEW_DAYS do
  begin
    day := NewDay(); day.Blinds := Blinds; day.Shirt := Shirt; t := TICK;
    repeat p := Dog.Choose(Dog.Sense(day, t)); at := at + Ord(p); t := t + TICK; until t >= day.Comes;
    there := there + Ord(p);
  end;
  WriteLn(Format('%-36s%10.1f %%%14.1f', [Name, 100 * there / NEW_DAYS, at * TICK / NEW_DAYS])); Flush(Output); RandSeed := luck; Result := there;
end;

procedure Away(Dog: TDog);
var d, i, at: integer; day: TDay;
begin
  day := NewDay(); Write('She is away. At the door on day 1, 2, 3, 4: ');
  for d := 0 to 3 do begin at := 0; for i := 1 to 288 do at := at + Ord(Dog.Choose(Dog.Sense(day, 24 * d + i * TICK))); Write(Format('%5.0f %%', [100 * at / 288])); end;
  WriteLn; WriteLn;
end;

procedure Diary(Dog: TDog; Shirt: double; const Name: string);
var i: integer; day: TDay; s: TSmells; sofa, door: single;
begin
  day := NewDay(); day.Comes := 9; day.Shirt := Shirt; WriteLn(Name);
  for i := 0 to 18 do
  begin
    s := Dog.Sense(day, 0.5 * i + 0.01); Dog.Compute(s, sofa, door);
    WriteLn(Format('%5s  %-22s door %5.2f  %s', [Format('%d:%.2d', [8 + i div 2, 30 * (i mod 2)]), StringOfChar('*', Max(0, Round(20 * s[0]))), door, Copy('sofa DOOR', 1 + 5 * Ord(door > sofa), 4)]));
  end;
  WriteLn;
end;

// The dog and his tests for the page. NoNose: the normal days of the dog that never could smell her.
function PageData(const Net: string; Normal, Blinds, Shirt, NoNose: integer): string;
begin
  Result := Format('{"tick":%s,"fades":%s,"coffee":%s,"shirt":%s,"days":%d,"pays":%d,"cost":%s,"tested":%d,"atDoor":{"normal":%d,"blinds":%d,"shirt":%d,"noNose":%d},"net":%s}',
    [JsonNumber(TICK, 12), JsonNumber(FADES, 2), JsonNumber(COFFEE, 2), JsonNumber(SHIRT_SMELL, 2), DAYS, PAYS, JsonNumber(COST, 1), NEW_DAYS, Normal, Blinds, Shirt, NoNose, Net]);
end;

var Dog: TDog; Seed: integer; Began: TDateTime; nose: boolean; Net: string; Normal: array[boolean] of integer; Dark, Shirted, d: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 2); Began := Now();
  for nose := true downto false do
  begin
    RandSeed := Seed; Dog := TDog.Create(); Dog.HasNose := nose; Dog.GrowUp();
    if nose then WriteLn(Format('%-36s%12s%14s', ['He smells her', 'at the door', 'hours there'])) else WriteLn(Format('%-36s%12s%14s', ['He never could smell her', 'when she comes', 'a day']));
    Normal[nose] := Row(Dog, 'a normal day', false, 0); d := Row(Dog, 'blinds down', true, 0);
    if nose then begin Dark := d; Net := JsonNet(Dog.FNet); Shirted := Row(Dog, 'her T-shirt on the sofa at noon', false, SHIRT_SMELL); Away(Dog); Diary(Dog, 0, 'A day (stars: her smell; what the door is worth to him; where he is)'); Diary(Dog, SHIRT_SMELL, 'The day with the T-shirt'); end;
    Dog.Free;
  end;
  WriteLn((Now() - Began) * 24 * 3600:0:0, ' seconds');
  SavePage('DogWithoutAClock.html', PageText('A dog without a clock', 'dogView', PageData(Net, Normal[true], Dark, Shirted, Normal[false]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
