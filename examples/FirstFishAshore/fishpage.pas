unit fishpage;
(*
fishpage: the data of the page FirstFishAshore.html, and the texts that the page and the program share. It lets mothers of the orange
family and of the blue family walk once more and records them. fishview.js draws the page; ../shared has the rest. After a change to
fishview.js or fishview.css:
  fpcres -of res -o fishview.res fishview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface
uses mudfish;

const
  GENERATIONS = 80;              // at most
  TITLE = 'The first fish ashore: who teaches her to walk?';
  PROBLEM = 'A pond dries out, and the next one is 5 metres away over land. ' +
    'But no fish can walk, and nobody can teach them.';
  REASON = 'The changes are blind in both families: nobody knows which one helps. Only the choice differs.';

type
  // One mother of every generation, from 1 to Last.
  TFamilyLine = record
    Last: integer;
    Reached: array[1..GENERATIONS] of double;      // m
    Mothers: array[1..GENERATIONS] of TGenome;
  end;

function Furthest(const Line: TFamilyLine): integer;
// What the visitor asks after the walks of the orange family.
function QuestionText(const Orange: TFamilyLine): string;
// How far the blue family got, and in how many generations.
function BlueText(const Orange, Blue: TFamilyLine): string;
// What follows from this run, in one or two sentences.
function FollowsText(const Orange, Blue: TFamilyLine): string;
procedure SaveFishPage(const Orange, Blue: TFamilyLine);

implementation

{$R fishview.res}

uses Math, SysUtils, examplepage;

const
  DECISIONS_PER_FRAME = 2;
  STAGES = 5;                    // at most: the first mother, the one that got furthest, and some between them
  MUD_LEFT = -5.0; MUD_CELL = 0.02; MUD_POINTS = 600;

type
  TRecorder = class
  private
    FDecisions: integer;
    FFrames, FNewest: string;    // 2 bytes for each coordinate, in mm
    procedure Watch(const Body: TBody);
  public
    function WalkData(Brain: TBrain; const Mother: TGenome): string;
  end;

procedure TRecorder.Watch(const Body: TBody);
var i: integer;

  procedure AddCoordinate(Metres: double);
  var Millimetres: word;
  begin
    Millimetres := word(EnsureRange(Round(1000 * Metres), Low(smallint), High(smallint)));
    FNewest := FNewest + Chr(Lo(Millimetres)) + Chr(Hi(Millimetres));
  end;

begin
  FNewest := '';
  for i := 0 to NODES - 1 do begin AddCoordinate(Body.P[i].X); AddCoordinate(Body.P[i].Y); end;
  if FDecisions mod DECISIONS_PER_FRAME = 0 then FFrames := FFrames + FNewest;
  Inc(FDecisions);
end;

// The last frame is always the end of the walk.
function TRecorder.WalkData(Brain: TBrain; const Mother: TGenome): string;
var Time: double;
begin
  FDecisions := 0; FFrames := '';
  Walk(Brain, Mother, Time, SUBSTEPS, @Watch);
  if (FDecisions - 1) mod DECISIONS_PER_FRAME <> 0 then FFrames := FFrames + FNewest;
  Result := '{"seconds":' + JsonNumber(Time, 3) + ',"frames":' + JsonBytes(FFrames) + '}';
end;

function Furthest(const Line: TFamilyLine): integer;
var n: integer;
begin
  Result := 1;
  for n := 2 to Line.Last do if Line.Reached[n] > Line.Reached[Result] then Result := n;
end;

function QuestionText(const Orange: TFamilyLine): string;
begin
  if Orange.Reached[Furthest(Orange)] >= POND then Result := 'Was it the choice of the best daughter? Or are many small changes enough?'
  else Result := 'Did the choice of the best daughter help? Or do many small changes get just as far?';
end;

function BlueText(const Orange, Blue: TFamilyLine): string;
var Best: double;
begin
  Best := Blue.Reached[Furthest(Blue)];
  if Orange.Last < Blue.Last then Result := Format('The blue family had %d generations, the orange one only %d. ', [Blue.Last, Orange.Last])
  else Result := Format('Both families had %d generations. ', [Blue.Last]);
  if Round(100 * Best) > 0 then Result := Result + Format('The best blue mother got %s m.', [JsonNumber(Best, 2)])
  else Result := Result + 'No blue mother got beyond the start.';
end;

function FollowsText(const Orange, Blue: TFamilyLine): string;
const ONLY_CHANCE = 'one can only choose among the daughters that chance brings.';
var OrangeBest, BlueBest: double;
begin
  OrangeBest := Orange.Reached[Furthest(Orange)]; BlueBest := Blue.Reached[Furthest(Blue)];
  if (OrangeBest >= POND) and (BlueBest >= POND) then Result := 'Here both families reached the new pond, so this run does not show that the choice matters.'
  else if OrangeBest >= POND then
    Result := 'No teacher was needed: blind changes and the choice of the best walker were enough.'
  else if (OrangeBest > 1) and (OrangeBest > BlueBest) then
    Result := 'The choice brought the orange family further than the blue one, but not to the new pond: ' + ONLY_CHANCE
  else Result := 'This time the choice helped little or not at all: ' + ONLY_CHANCE;
end;

// The first generation that covers the given part of the way from the first mother to the furthest one.
function FirstToCover(const Line: TFamilyLine; Part: double): integer;
var Wanted: double;
begin
  Wanted := Line.Reached[1] + Part * (Line.Reached[Furthest(Line)] - Line.Reached[1]);
  Result := 1;
  while (Result < Furthest(Line)) and (Line.Reached[Result] < Wanted) do Inc(Result);
end;

function DistancesData(const Line: TFamilyLine): string;
var Distances: string; n: integer;
begin
  Distances := '';
  for n := 1 to Line.Last do AddItem(Distances, JsonNumber(Line.Reached[n], 2));
  Result := '[' + Distances + ']';
end;

procedure SaveFishPage(const Orange, Blue: TFamilyLine);
var Brain: TBrain; Recorder: TRecorder; StageList, Mud: string; i, n, Shown: integer;
begin
  Brain := TBrain.Create(); Recorder := TRecorder.Create();
  StageList := ''; Mud := ''; Shown := 0;
  for i := 0 to STAGES - 1 do
  begin
    n := FirstToCover(Orange, i / (STAGES - 1));
    if n = Shown then continue;
    AddItem(StageList, '{"generation":' + IntToStr(n) + ',"walks":[' + Recorder.WalkData(Brain, Orange.Mothers[n]) + ',' +
      Recorder.WalkData(Brain, Blue.Mothers[n]) + ']}');
    Shown := n;
  end;
  for i := 0 to MUD_POINTS do AddItem(Mud, JsonNumber(Ground(MUD_LEFT + i * MUD_CELL), 3));
  Recorder.Free; Brain.Free;
  SavePage('FirstFishAshore.html', PageText(TITLE, 'fishView',
    '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"reason":' + JsonText(REASON) +
    ',"blueText":' + JsonText(BlueText(Orange, Blue)) + ',"question":' + JsonText(QuestionText(Orange)) + ',"follows":' + JsonText(FollowsText(Orange, Blue)) + ',"pond":' + JsonNumber(POND, 2) + ',"seconds":' + IntToStr(SECONDS) + ',"daughters":' + IntToStr(DAUGHTERS) +
    ',"framesPerSecond":' + IntToStr(HZ div DECISIONS_PER_FRAME) +
    ',"mud":{"left":' + JsonNumber(MUD_LEFT, 2) + ',"cell":' + JsonNumber(MUD_CELL, 2) + ',"heights":[' + Mud + ']}' +
    ',"water":[' + JsonNumber(WaterLevel(0), 3) + ',' + JsonNumber(WaterLevel(POND), 3) + ']' +
    ',"distances":[' + DistancesData(Orange) + ',' + DistancesData(Blue) + '],"stages":[' + StageList + ']}'));
end;

end.
