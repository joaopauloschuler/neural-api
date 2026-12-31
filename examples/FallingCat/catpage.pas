unit catpage;
(*
catpage: the data of the page FallingCat.html, and the texts that page and terminal share. It records falls of the grey cat, of the
orange cat, and of the orange cat with a buttered toast on its back. catview.js draws the page; ../shared has the rest. After a
change to catview.js or catview.css:
  fpcres -of res -o catview.res catview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface
uses twistingcat;

const
  TITLE = 'How can a falling cat turn over with nothing to push against?';
  PROBLEM = 'A cat falls with its feet up and must turn over before it lands. But in the air it has nothing to push against: when its ' +
    'front half turns one way, its rear half must turn the other way. So how can it get round?';
  TOAST_RULE = 'The rule: as soon as one of them is the right way up, the other one gets the muscles.';

type
  // What the tests of the program have found.
  TResults = record
    Falls, OrangeLanded, GreyLanded: integer;
    TurnedFar, TurnedBack: double;               // degrees in one fall: halves with the legs pulled in, halves with the legs stretched out
    PairFalls, PairSeconds: integer;             // of cat and toast, who take turns with the muscles
    PairTurns: double;                           // the mean
  end;

function HasLearned(const Results: TResults): boolean;
// Whether the fall shows that a half turns far with its legs pulled in, while the other one turns back only a little.
function LegsHelp(const Results: TResults): boolean;
function FollowsText(const Results: TResults): string;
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

function HasLearned(const Results: TResults): boolean;
begin
  Result := Results.OrangeLanded >= Results.Falls div 2;
end;

function LegsHelp(const Results: TResults): boolean;
begin
  Result := (Results.TurnedBack > 0) and (Results.TurnedFar > 2 * Results.TurnedBack);
end;

function FollowsText(const Results: TResults): string;
begin
  if not HasLearned(Results) then Result := 'This orange cat has not learned to turn over. It needs more practice.'
  else if LegsHelp(Results) then Result := 'You can turn over with nothing to push against, if one half of you turns far while the other half turns back only a little.'
  else Result := 'You can turn over with nothing to push against, if you move your muscles in the right order.';
end;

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

// One fall with the feet up at the start, the same start as in the fall that the program follows.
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
  SavePage('FallingCat.html', PageText(TITLE, 'catView',
    '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"toastRule":' + JsonText(TOAST_RULE) + ',"follows":' + JsonText(FollowsText(Results)) +
    ',"hasLearned":' + BoolToStr(HasLearned(Results), 'true', 'false') + ',"legsHelp":' + BoolToStr(LegsHelp(Results), 'true', 'false') +
    ',"turnedFar":' + JsonNumber(Results.TurnedFar, 0) + ',"turnedBack":' + JsonNumber(Results.TurnedBack, 0) +
    ',"gravity":' + JsonNumber(GRAVITY, 2) + ',"samplesPerSecond":' + IntToStr(SAMPLES_PER_SECOND) + ',"sampleSize":' + IntToStr(SAMPLE_SIZE) +
    ',"falls":' + IntToStr(Results.Falls) + ',"orangeLanded":' + IntToStr(Results.OrangeLanded) + ',"greyLanded":' + IntToStr(Results.GreyLanded) +
    ',"pair":{"falls":' + IntToStr(Results.PairFalls) + ',"seconds":' + IntToStr(Results.PairSeconds) + ',"turns":' + JsonNumber(Results.PairTurns, 1) + '}' +
    ',"orange":' + FallData(G, ruCat, false, FALL) + ',"grey":' + FallData(G, ruStiff, false, FALL) +
    ',"toast":' + FallData(G, ruTurns, true, TOAST_SECONDS) + '}'));
end;

end.
