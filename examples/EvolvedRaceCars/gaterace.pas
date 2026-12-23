unit gaterace;
(*
gaterace: a tiny 2-D car race for reward experiments. No neural network in here.

- TRaceTrack: a road (straights, round corners and one roundabout) with gates across it at an even spacing, a
  finish line at the end, and look-up tables for "how far is the wall" and "how far along the road is this".
- TRaceRun: one car on that track. Feed it steering and throttle, read distances to the walls and the speed.

A car cannot stop or reverse. Touching a wall or crossing the finish line ends the run; so does the clock.
A gate taken at time t pays again from t + ReArm on (ReArm < 0: it pays only once). Either direction counts.
Every rule is symmetric in left and right and nothing in here knows about driving in circles.

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses Math;

const
  RACE_RAYS = 7;
  RAY_ANGLES: array[0..RACE_RAYS - 1] of single = (-90, -50, -20, 0, 20, 50, 90);   // degrees, left is positive
  RAY_MAX = 40.0;        // metres a car can see
  HALF_ROAD = 5.5;       // half the width of the road, metres
  CAR_BODY = 1.1;        // a car touches the wall when its centre is this close
  DT = 0.05;             // seconds per step
  SPEED_MIN = 6.0;       // metres per second: a car never stops
  SPEED_MAX = 28.0;
  ACCEL = 14.0;          // full throttle
  BRAKE = 26.0;          // throttle -1
  TURN_MIN = 5.0;        // tightest turning radius, metres
  GRIP = 42.0;           // largest sideways acceleration: fast cars turn wider
  CELL = 0.5;            // look-up grid, metres
  GRID_W = 200;
  GRID_H = 300;
  GRID_X = -50.0;
  GRID_Y = -8.0;

type
  TPoint2 = record x, y: single; end;
  // a piece of the centre line; s is the distance from the start line
  TPiece = record a, b: TPoint2; sa, sb: single; end;
  TGate = record a, b: TPoint2; s: single; end;
  TRunEnd = (reClock, reWall, reFinish);

  TRaceTrack = class
  private
    FWall, FAlong: array[0..GRID_H - 1, 0..GRID_W - 1] of single;
    procedure AddPiece(const a, b: TPoint2; sa, sb: single);
    procedure AddGate(const at: TPoint2; Heading, s: single);
    procedure FillTables();
  public
    Pieces: array of TPiece;
    Gates: array of TGate;
    FinishAt: TGate;
    Start: TPoint2;
    StartHeading: single;
    Length: single;              // start line to finish line
    RingX, RingY, RingR: single; // the roundabout
    constructor Create();
    function Wall(x, y: single): single;   // distance to the nearest wall; 0 or less: off the road
    function Along(x, y: single): single;  // distance along the road
  end;

  TRaceRun = object
    Track: TRaceTrack;
    x, y, Heading, Speed: single;
    Steps, GatesTaken: integer;
    Furthest: single;                      // furthest distance along the road, metres
    Ended: boolean;
    HowEnded: TRunEnd;
    LastGate: integer;                     // gate taken in the latest step, or -1
    ReArm: single;
    Taken: array of integer;               // step in which each gate last paid
    Different: integer;                    // number of different gates taken
    procedure Init(ATrack: TRaceTrack; AReArm: single);
    function Ray(Index: integer): single;  // metres to the wall in that direction, at most RAY_MAX
    procedure Step(Steer, Throttle: single; MaxSteps: integer);   // both -1..1
  end;

implementation

const
  GATE_EVERY = 21.0;     // metres between gates, everywhere on the road

function P2(x, y: single): TPoint2;
begin Result.x := x; Result.y := y; end;

procedure TRaceTrack.AddPiece(const a, b: TPoint2; sa, sb: single);
begin
  SetLength(Pieces, System.Length(Pieces) + 1);
  Pieces[High(Pieces)].a := a; Pieces[High(Pieces)].b := b;
  Pieces[High(Pieces)].sa := sa; Pieces[High(Pieces)].sb := sb;
end;

procedure TRaceTrack.AddGate(const at: TPoint2; Heading, s: single);
var g: TGate;
begin
  g.a := P2(at.x - Sin(Heading) * HALF_ROAD, at.y + Cos(Heading) * HALF_ROAD);
  g.b := P2(at.x + Sin(Heading) * HALF_ROAD, at.y - Cos(Heading) * HALF_ROAD);
  g.s := s;
  SetLength(Gates, System.Length(Gates) + 1);
  Gates[High(Gates)] := g;
end;

constructor TRaceTrack.Create();
const
  CORNER = 12.0;
  // the road before and after the roundabout: corners of a polyline, rounded below
  BEFORE: array[0..5] of TPoint2 = ((x: -38; y: 6), (x: 38; y: 6), (x: 38; y: 34), (x: -38; y: 34), (x: -38; y: 61), (x: 0; y: 61));
  ENTRY: TPoint2 = (x: 0; y: 79);
  LEAVE: TPoint2 = (x: 0; y: 113);
  AFTER: array[0..1] of TPoint2 = ((x: 0; y: 129), (x: 36; y: 129));
var
  s, NextGate: single;
  Last: TPoint2;

  procedure LineTo(const b: TPoint2);
  var d, k, h: single;
  begin
    d := Hypot(b.x - Last.x, b.y - Last.y);
    if d < 1e-4 then exit;
    h := ArcTan2(b.y - Last.y, b.x - Last.x);
    while NextGate <= s + d do
    begin
      k := (NextGate - s) / d;
      AddGate(P2(Last.x + (b.x - Last.x) * k, Last.y + (b.y - Last.y) * k), h, NextGate);
      NextGate := NextGate + GATE_EVERY;
    end;
    AddPiece(Last, b, s, s + d);
    s := s + d; Last := b;
  end;

  // a straight towards corner c, then a round bend towards d
  procedure Bend(const c, d: TPoint2);
  const N = 16;
  var h1, h2, t: single; o, p: TPoint2; i: integer;
  begin
    h1 := ArcTan2(c.y - Last.y, c.x - Last.x);
    h2 := ArcTan2(d.y - c.y, d.x - c.x);
    LineTo(P2(c.x - Cos(h1) * CORNER, c.y - Sin(h1) * CORNER));
    o := P2(Last.x + Cos(h2) * CORNER, Last.y + Sin(h2) * CORNER);    // all bends are 90 degrees
    for i := 1 to N do
    begin
      t := i / N * Pi / 2;
      p.x := o.x - Cos(h2) * CORNER * Cos(t) + Cos(h1) * CORNER * Sin(t);
      p.y := o.y - Sin(h2) * CORNER * Cos(t) + Sin(h1) * CORNER * Sin(t);
      LineTo(p);
    end;
  end;

  procedure Roundabout();
  const N = 40;
  var i, side: integer; t0, t1, half: single;
  begin
    RingX := ENTRY.x; RingY := (ENTRY.y + LEAVE.y) / 2; RingR := (LEAVE.y - ENTRY.y) / 2;
    half := Pi * RingR;
    for side := 0 to 1 do
      for i := 0 to N - 1 do
      begin
        t0 := i / N * Pi; t1 := (i + 1) / N * Pi;
        AddPiece(P2(RingX + (2 * side - 1) * RingR * Sin(t0), RingY - RingR * Cos(t0)),
                 P2(RingX + (2 * side - 1) * RingR * Sin(t1), RingY - RingR * Cos(t1)), s + i / N * half, s + (i + 1) / N * half);
      end;
    while NextGate < s + half - 4 do       // the same spacing on both sides of the island
    begin
      t0 := (NextGate - s) / RingR;
      for side := 0 to 1 do
        AddGate(P2(RingX + (2 * side - 1) * RingR * Sin(t0), RingY - RingR * Cos(t0)), Pi * (1 - side) + (2 * side - 1) * t0, NextGate);
      NextGate := NextGate + GATE_EVERY;
    end;
    s := s + half; Last := LEAVE;
  end;

begin
  inherited Create();
  Start := BEFORE[0]; StartHeading := 0; Last := Start; s := 0; NextGate := GATE_EVERY;
  Bend(BEFORE[1], BEFORE[2]); Bend(BEFORE[2], BEFORE[3]); Bend(BEFORE[3], BEFORE[4]);
  Bend(BEFORE[4], BEFORE[5]); Bend(BEFORE[5], ENTRY); LineTo(ENTRY);
  Roundabout();
  Bend(AFTER[0], AFTER[1]); LineTo(AFTER[1]);
  Length := s;
  if Gates[High(Gates)].s > Length - 6 then SetLength(Gates, System.Length(Gates) - 1);
  AddGate(AFTER[1], 0, Length);            // the finish line is built like a gate but pays nothing
  FinishAt := Gates[High(Gates)];
  SetLength(Gates, System.Length(Gates) - 1);
  FillTables();
end;

procedure TRaceTrack.FillTables();
var
  ix, iy, i: integer;
  px, py, dx, dy, k, d, best, bestS: single;
  Inside: array of array of boolean;
  jx, jy, R: integer;
  m: single;
begin
  SetLength(Inside, GRID_H, GRID_W);
  for iy := 0 to GRID_H - 1 do for ix := 0 to GRID_W - 1 do
  begin
    px := GRID_X + ix * CELL; py := GRID_Y + iy * CELL;
    best := 1e9; bestS := 0;
    for i := 0 to High(Pieces) do with Pieces[i] do
    begin
      dx := b.x - a.x; dy := b.y - a.y;
      k := EnsureRange(((px - a.x) * dx + (py - a.y) * dy) / (dx * dx + dy * dy), 0, 1);
      d := Hypot(px - a.x - k * dx, py - a.y - k * dy);
      if d < best then begin best := d; bestS := sa + k * (sb - sa); end;
    end;
    FAlong[iy, ix] := bestS;
    FWall[iy, ix] := HALF_ROAD - best;     // exact beside a single piece of road
    Inside[iy, ix] := best < HALF_ROAD;
  end;
  // Where roads meet, the wall is further than the nearest centre line suggests: measure it on the grid.
  R := Ceil(3 * HALF_ROAD / CELL);
  for iy := 0 to GRID_H - 1 do for ix := 0 to GRID_W - 1 do
    if Inside[iy, ix] then
    begin
      m := 1e9;
      for jy := Max(0, iy - R) to Min(GRID_H - 1, iy + R) do for jx := Max(0, ix - R) to Min(GRID_W - 1, ix + R) do
        if not Inside[jy, jx] then
          m := Min(m, Hypot((jx - ix) * CELL, (jy - iy) * CELL) + FWall[jy, jx]);
      FWall[iy, ix] := Max(FWall[iy, ix], m);
    end;
end;

function TRaceTrack.Wall(x, y: single): single;
var fx, fy: single; ix, iy: integer;
begin
  fx := (x - GRID_X) / CELL; fy := (y - GRID_Y) / CELL;
  ix := Trunc(fx); iy := Trunc(fy);
  if (fx < 0) or (fy < 0) or (ix >= GRID_W - 1) or (iy >= GRID_H - 1) then exit(-1);
  fx := fx - ix; fy := fy - iy;
  Result := (FWall[iy, ix] * (1 - fx) + FWall[iy, ix + 1] * fx) * (1 - fy)
    + (FWall[iy + 1, ix] * (1 - fx) + FWall[iy + 1, ix + 1] * fx) * fy;
end;

function TRaceTrack.Along(x, y: single): single;
begin
  Result := FAlong[EnsureRange(Round((y - GRID_Y) / CELL), 0, GRID_H - 1), EnsureRange(Round((x - GRID_X) / CELL), 0, GRID_W - 1)];
end;

function Crosses(const g: TGate; x0, y0, x1, y1: single): boolean;
  function Side(ax, ay, bx, by, px, py: single): single; inline;
  begin Result := (bx - ax) * (py - ay) - (by - ay) * (px - ax); end;
begin
  Result := (Side(g.a.x, g.a.y, g.b.x, g.b.y, x0, y0) > 0) <> (Side(g.a.x, g.a.y, g.b.x, g.b.y, x1, y1) > 0);
  if Result then
    Result := (Side(x0, y0, x1, y1, g.a.x, g.a.y) > 0) <> (Side(x0, y0, x1, y1, g.b.x, g.b.y) > 0);
end;

procedure TRaceRun.Init(ATrack: TRaceTrack; AReArm: single);
var i: integer;
begin
  Track := ATrack; ReArm := AReArm;
  x := Track.Start.x; y := Track.Start.y; Heading := Track.StartHeading; Speed := SPEED_MIN;
  Steps := 0; GatesTaken := 0; Different := 0; Furthest := 0; Ended := false; HowEnded := reClock; LastGate := -1;
  SetLength(Taken, Length(Track.Gates));
  for i := 0 to High(Taken) do Taken[i] := -1;
end;

function TRaceRun.Ray(Index: integer): single;
var c, s, d: single;
begin
  SinCos(Heading + DegToRad(RAY_ANGLES[Index]), s, c);
  Result := 0;
  repeat
    d := Track.Wall(x + c * Result, y + s * Result);
    Result := Result + Max(d, 0.25);
  until (d < 0.1) or (Result >= RAY_MAX);
  Result := Min(Result, RAY_MAX);
end;

procedure TRaceRun.Step(Steer, Throttle: single; MaxSteps: integer);
var x0, y0, turn: single; i: integer;
begin
  if Ended then exit;
  Inc(Steps); LastGate := -1;
  if Throttle > 0 then Speed := Speed + Throttle * ACCEL * DT else Speed := Speed + Throttle * BRAKE * DT;
  Speed := EnsureRange(Speed, SPEED_MIN, SPEED_MAX);
  turn := Min(Speed / TURN_MIN, GRIP / Speed);        // radians per second at full lock
  Heading := Heading + EnsureRange(Steer, -1, 1) * turn * DT;
  x0 := x; y0 := y;
  x := x + Cos(Heading) * Speed * DT; y := y + Sin(Heading) * Speed * DT;
  for i := 0 to High(Track.Gates) do
    if Crosses(Track.Gates[i], x0, y0, x, y) then
      if (Taken[i] < 0) or ((ReArm >= 0) and ((Steps - Taken[i]) * DT >= ReArm)) then
      begin
        if Taken[i] < 0 then Inc(Different);
        Taken[i] := Steps; Inc(GatesTaken); LastGate := i;
      end;
  if Track.Wall(x, y) < CAR_BODY then begin Ended := true; HowEnded := reWall; end
  else
  begin
    Furthest := Max(Furthest, Track.Along(x, y));
    if Crosses(Track.FinishAt, x0, y0, x, y) then
    begin
      Furthest := Track.Length; Ended := true; HowEnded := reFinish;
    end
    else if Steps >= MaxSteps then Ended := true;
  end;
end;

end.
