unit catpage;
(*
catpage: the data of the page FallingCat.html. It records falls of the trained cat, of a stiff cat, and of the cat with a slice
of toast that wants the opposite. catview.js draws the page; ../shared has the rest. After a change to catview.js or catview.css:
  fpcres -of res -o catview.res catview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface
uses twistingcat;

type
  // What the tests of the program have found.
  TResults = record
    Falls, CatLanded, StiffLanded: integer;
    DuelFalls, DuelSeconds: integer;
    DuelTurns: double;                           // the mean
  end;

procedure SaveCatPage(const G: TGenome; const Results: TResults);

implementation

{$R catview.res}

uses SysUtils, examplepage;

const
  SAMPLES_PER_SECOND = 120;
  SAMPLE_SIZE = 18;
  TOAST_SECONDS = 8;

type
  TSamples = array of single;

// The 18 numbers of a moment: both halves -> world, the waist from the centre of mass, legs, spin around x in g m2/s, turns, muscles.
procedure AddSample(var Samples: TSamples; Arena: TArena; Toast: boolean; const Front, Rear, Total: TVec);
var At, i: integer; Cat: TFaller; Points: TPoints; Middle: TVec; Mass: double;

  procedure Add(Value: double);
  begin
    Samples[At] := Value; Inc(At);
  end;

  procedure AddTurn(const Q: TQuat);
  begin
    Add(Q.W); Add(Q.X); Add(Q.Y); Add(Q.Z);
  end;

begin
  At := System.Length(Samples); SetLength(Samples, At + SAMPLE_SIZE);
  Cat := Arena.Cats[0]; Points := InWorld(Cat); Middle := Default(TVec); Mass := 0;
  for i := 0 to High(Points) do
  begin
    Mass := Mass + PointMass(i, Toast);
    Middle.X := Middle.X + PointMass(i, Toast) * Points[i].X; Middle.Y := Middle.Y + PointMass(i, Toast) * Points[i].Y;
    Middle.Z := Middle.Z + PointMass(i, Toast) * Points[i].Z;
  end;
  AddTurn(Cat.Q); AddTurn(RearQ(Cat));
  Add(-Middle.X / Mass); Add(-Middle.Y / Mass); Add(-Middle.Z / Mass);
  Add(Cat.Pose[3]); Add(Cat.Pose[4]);
  Add(1000 * Front.X); Add(1000 * Rear.X); Add(1000 * Total.X);
  Add(Arena.Turns[0]); Add(Arena.Muscles[0]);
end;

// One fall with the feet up at the start, the same start as the fall that the program prints.
function FallData(const G: TGenome; Rule: TRule; Toast: boolean; Seconds: double): string;
const H = 1 / (HZ * TEST_SUBSTEPS);
var Arena: TArena; Cat: TCrowd; Samples: TSamples; Before: TPoints; Front, Rear, Total: TVec; d, s: integer;
begin
  Arena := TArena.Create(G, Rule, Toast, 1); SetLength(Cat, 1); Drop(Cat[0], Pi, 0.05, 0); Arena.Start(Cat);
  Samples := nil; Front := Default(TVec); Rear := Front; Total := Front;
  AddSample(Samples, Arena, Toast, Front, Rear, Total);
  for d := 1 to Round(Seconds * HZ) do
  begin
    Arena.Plan();
    for s := 1 to TEST_SUBSTEPS do
    begin
      Before := InWorld(Arena.Cats[0]); Arena.Act(H);
      Spin(Before, InWorld(Arena.Cats[0]), H, Toast, Front, Rear, Total);
      if s mod (HZ * TEST_SUBSTEPS div SAMPLES_PER_SECOND) = 0 then AddSample(Samples, Arena, Toast, Front, Rear, Total);
    end;
    Arena.Decided();
  end;
  Result := '{"seconds":' + JsonNumber(Seconds, 3) + ',"onFeet":' + BoolToStr(Arena.Landed(1) = 1, 'true', 'false') +
    ',"onBack":' + BoolToStr(Arena.Landed(-1) = 1, 'true', 'false') + ',"samples":' + JsonSingles(Samples) + '}';
  Arena.Free;
end;

procedure SaveCatPage(const G: TGenome; const Results: TResults);
begin
  SavePage('FallingCat.html', PageText('A falling cat', 'catView',
    '{"gravity":' + JsonNumber(GRAVITY, 2) + ',"samplesPerSecond":' + IntToStr(SAMPLES_PER_SECOND) + ',"sampleSize":' + IntToStr(SAMPLE_SIZE) +
    ',"falls":' + IntToStr(Results.Falls) + ',"catLanded":' + IntToStr(Results.CatLanded) + ',"stiffLanded":' + IntToStr(Results.StiffLanded) +
    ',"duel":{"falls":' + IntToStr(Results.DuelFalls) + ',"seconds":' + IntToStr(Results.DuelSeconds) + ',"turns":' + JsonNumber(Results.DuelTurns, 1) + '}' +
    ',"cat":' + FallData(G, ruCat, false, FALL) + ',"stiff":' + FallData(G, ruStiff, false, FALL) +
    ',"toast":' + FallData(G, ruLoser, true, TOAST_SECONDS) + '}'));
end;

end.
