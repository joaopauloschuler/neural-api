unit blindspot;
(*
The world, the eye with its hole, and the network of BlindSpotWallpaper.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
interface
uses Classes, SysUtils, Math, neuralnetwork, neuralvolume;

const
  SIDE = 128;                                    // pixels of a picture of the eye, 0.163 degrees each
  HOLE_X = 104.5; HOLE_Y = 62.5;                 // the blind spot always sits at this place of the picture ...
  HOLE_RX = 17; HOLE_RY = 23;                    // ... and is 5.6 degrees wide and 7.5 high
  STAR_X = 9.5; STAR_Y = 53.5;                   // the place the eye looks at, 15.5 degrees to the left of the hole
  NOTHING = 0;                                   // what the pixels of the hole say: the same grey, always
  JUMP = 36;                                     // the eye jumps at most that far, in x and in y

  PATCH = 4;                                     // the network thinks in patches of 4 x 4 pixels, 48 numbers each
  WIDTH = 32;                                    // what it keeps of every patch
  BRUSHES = 4;                                   // so many colours in a picture that it paints
  BATCH = 2;
  LEARNING_RATE = 0.001;                         // Adam, falling to 2 % along a cosine

type
  TColor = array[0..2] of single;                // red, green, blue from -1 to 1
  TWallKind = (waPlain, waStripes, waChecks, waDots);
  TWall = record
    Kind: TWallKind;
    A, B: TColor;
    Period, Share, Angle, U, V: double;
  end;
  TShapeKind = (shDisc, shBox, shPolygon);
  TShape = record
    Kind: TShapeKind;
    X, Y, RX, RY, Angle: double;
    Color: TColor;
    Points: array of double;                     // polygon: x, y, x, y ... in units of RX and RY
  end;
  TShapes = array of TShape;
  TScene = record
    Wall: TWall;
    Things: TShapes;
  end;
  TWorldKind = (woWalls, woPlain, woDolls);      // what a network is trained on

const
  SKIN: TColor = (1, 0.56, 0.21);

function Color(R, G, B: double): TColor;
function RandomColor(): TColor;
function RandomWall(Kind: TWallKind): TWall;
function Disc(X, Y, RX, RY: double; const C: TColor; Angle: double = 0): TShape;
function Box(X, Y, RX, RY: double; const C: TColor; Angle: double = 0): TShape;
function Polygon(X, Y, RX, RY: double; const C: TColor; const P: array of double; Angle: double = 0): TShape;
procedure Add(var S: TShapes; const T: TShape);
procedure AddThing(var S: TShapes; X, Y, R: double);
// A toy like the king: coat and collar below, a head with a hat. X and Y are the middle of the head, R its radius. Everything has a random colour
// except the head: all dolls have the same skin.
procedure AddDoll(var S: TShapes; X, Y, R: double; Body, Head: boolean);
function RandomScene(World: TWorldKind; Kind: TWallKind): TScene;
function RandomKind(World: TWorldKind): TWallKind;
// Paints the scene as seen when the picture's left upper corner lies at (X, Y); V gives the size.
procedure Paint(const S: TScene; X, Y: integer; V: TNNetVolume; Fine: integer = 2);
function InHole(X, Y: integer): boolean;
procedure MakeHole(V: TNNetVolume);

type
  TEye = class
  private
    FNet: TNNet;
    FDistrust: TNNetLayer;
    FGlance, FNext, FWant: TNNetVolume;
    procedure Learn(World: TWorldKind);
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Train(World: TWorldKind; First, Last, All: integer);      // the batches from First to Last of a training with All batches
    procedure See(Glance, Picture: TNNetVolume);
    function Distrust(): TNNetVolume;            // where it paints over what the eye sees (white) and where it copies it (black)
    property Net: TNNet read FNet;
  end;

implementation

function Color(R, G, B: double): TColor;
begin
  Result[0] := R; Result[1] := G; Result[2] := B;
end;

function RandomColor(): TColor;
begin
  Result := Color(2 * Random - 1, 2 * Random - 1, 2 * Random - 1);
end;

function Distance(const A, B: TColor): double;
begin
  Result := (Abs(A[0] - B[0]) + Abs(A[1] - B[1]) + Abs(A[2] - B[2])) / 3;
end;

function RandomWall(Kind: TWallKind): TWall;
begin
  Result.Kind := Kind;
  Result.A := RandomColor();
  repeat Result.B := RandomColor(); until Distance(Result.A, Result.B) > 0.35;
  case Kind of
    waStripes: begin Result.Period := 8 + 16 * Random; Result.Share := 0.3 + 0.4 * Random; end;
    waChecks: begin Result.Period := 5 + 8 * Random; Result.Share := 0.5; end;
    else begin Result.Period := 8 + 10 * Random; Result.Share := 0.25 + 0.15 * Random; end;
  end;
  if Random(2) = 0 then Result.Angle := Random(2) * Pi / 2 else Result.Angle := Pi * Random;       // every other wall hangs straight
  Result.U := Random; Result.V := Random;
end;

function Shape(Kind: TShapeKind; X, Y, RX, RY: double; const C: TColor; Angle: double): TShape;
begin
  Result.Kind := Kind; Result.X := X; Result.Y := Y; Result.RX := RX; Result.RY := RY; Result.Color := C; Result.Angle := Angle; Result.Points := nil;
end;

function Disc(X, Y, RX, RY: double; const C: TColor; Angle: double): TShape;
begin
  Result := Shape(shDisc, X, Y, RX, RY, C, Angle);
end;

function Box(X, Y, RX, RY: double; const C: TColor; Angle: double): TShape;
begin
  Result := Shape(shBox, X, Y, RX, RY, C, Angle);
end;

function Polygon(X, Y, RX, RY: double; const C: TColor; const P: array of double; Angle: double): TShape;
var i: integer;
begin
  Result := Shape(shPolygon, X, Y, RX, RY, C, Angle);
  SetLength(Result.Points, Length(P));
  for i := 0 to High(P) do Result.Points[i] := P[i];
end;

procedure Add(var S: TShapes; const T: TShape);
begin
  SetLength(S, Length(S) + 1);
  S[High(S)] := T;
end;

// A loose object: a disc, box, triangle or star, often with a rim and with something on it
procedure AddThing(var S: TShapes; X, Y, R: double);
var T: TShape; i: integer; P: array[0..19] of double; F: double;
begin
  case Random(4) of
    0: T := Disc(X, Y, R, R * (0.6 + 0.4 * Random), RandomColor());
    1: T := Box(X, Y, R, R * (0.3 + 0.7 * Random), RandomColor());
    2: T := Polygon(X, Y, R, R, RandomColor(), [0, -1, 0.9, 0.7, -0.9, 0.7]);
    else
    begin
      for i := 0 to 9 do
      begin
        F := 1 - 0.55 * (i mod 2);
        P[2 * i] := F * Sin(i * Pi / 5); P[2 * i + 1] := -F * Cos(i * Pi / 5);
      end;
      T := Polygon(X, Y, R, R, RandomColor(), P);
    end;
  end;
  T.Angle := 2 * Pi * Random;
  Add(S, T);
  if Random(2) = 0 then                          // a rim: the same shape again, smaller
  begin
    T.RX := T.RX * 0.8; T.RY := T.RY * 0.8; T.Color := RandomColor(); Add(S, T);
  end;
  for i := 1 to Random(3) do
    Add(S, Disc(X + R * (Random - 0.5) * 0.7, Y + R * (Random - 0.5) * 0.7, R * (0.1 + 0.2 * Random), R * (0.1 + 0.2 * Random), RandomColor()));
end;

function RandomKind(World: TWorldKind): TWallKind;
begin
  if World = woPlain then Exit(waPlain);
  case Random(7) of
    0: Result := waPlain;
    1, 2: Result := waStripes;
    3, 4: Result := waChecks;
    else Result := waDots;
  end;
end;

procedure AddDoll(var S: TShapes; X, Y, R: double; Body, Head: boolean);
var Coat, Trim, Hat: TColor; i: integer;
begin
  Coat := RandomColor(); Trim := RandomColor(); Hat := RandomColor();
  if Body then
  begin
    Add(S, Disc(X, Y + 5.4 * R, 1.9 * R, 3.6 * R, Coat));
    Add(S, Disc(X, Y + 1.95 * R, 1.36 * R, 0.5 * R, Trim));
  end;
  if not Head then Exit;
  Add(S, Disc(X, Y, R, R, Color(-0.3, -0.67, -0.8)));
  Add(S, Disc(X, Y, 0.92 * R, 0.92 * R, SKIN));
  for i := 0 to 1 do Add(S, Disc(X + (0.7 * i - 0.35) * R, Y - 0.1 * R, 0.14 * R, 0.14 * R, Color(-0.8, -0.8, -0.8)));
  Add(S, Box(X, Y - 1.1 * R, 0.8 * R, 0.4 * R, Hat));
end;

function RandomScene(World: TWorldKind; Kind: TWallKind): TScene;
var i: integer;

  function Place(): double;                      // anywhere in this picture or the next one
  begin
    Result := (SIDE + 2 * JUMP) * Random - JUMP;
  end;

begin
  Result.Wall := RandomWall(Kind);
  Result.Things := nil;
  if World <> woDolls then
    for i := 1 to Random(6) do AddThing(Result.Things, Place(), Place(), 4 * Exp(Random * Ln(7)))        // 4 to 28 pixels
  else
  begin                                          // one of the dolls always has its head in the hole or almost
    for i := 1 to Random(3) do AddDoll(Result.Things, Place(), Place(), 8 + 4 * Random, true, true);
    AddDoll(Result.Things, HOLE_X + 12 * (Random - 0.5), HOLE_Y + 6 + 12 * (Random - 0.5), 8 + 4 * Random, true, true);
  end;
end;

// The pattern of the wall at Fine x Fine places in every pixel, counted in 65536ths of a period
procedure PaintWall(const W: TWall; X, Y: integer; V: TNNetVolume; Fine: integer);
const ONE = 65536;
var px, py, s, c, n, DU, DV, u, v_, Share, Hits, P: integer; CX, CY, wx, wy, F: double; Row: array of integer;
begin
  CX := Cos(W.Angle) / W.Period * ONE; CY := Sin(W.Angle) / W.Period * ONE;
  DU := Round(CX / Fine); DV := -Round(CY / Fine); Share := Round(W.Share * ONE);
  Row := nil; SetLength(Row, V.SizeX);
  for py := 0 to V.SizeY - 1 do
  begin
    for px := 0 to V.SizeX - 1 do Row[px] := 0;
    if W.Kind <> waPlain then for s := 0 to Fine - 1 do
    begin
      wx := X + 0.5 / Fine; wy := Y + py + (s + 0.5) / Fine;
      u := Round(wx * CX + wy * CY + (W.U + 64) * ONE); v_ := Round(wy * CX - wx * CY + (W.V + 64) * ONE);
      for px := 0 to V.SizeX - 1 do
      begin
        Hits := 0;
        for n := 1 to Fine do
        begin
          case W.Kind of
            waStripes: if u and (ONE - 1) < Share then Inc(Hits);
            waChecks: Inc(Hits, ((u xor v_) shr 16) and 1);
            else if Sqr((u and (ONE - 1)) / ONE - 0.5) + Sqr((v_ and (ONE - 1)) / ONE - 0.5) < W.Share * W.Share then Inc(Hits);
          end;
          Inc(u, DU); Inc(v_, DV);
        end;
        Inc(Row[px], Hits);
      end;
    end;
    P := py * V.SizeX * 3;
    for px := 0 to V.SizeX - 1 do
    begin
      F := Row[px] / (Fine * Fine);
      for c := 0 to 2 do V.FData[P + c] := W.A[c] + F * (W.B[c] - W.A[c]);
      Inc(P, 3);
    end;
  end;
end;

function Inside(const T: TShape; u, v: double): boolean;
var i, j, n: integer;
begin
  case T.Kind of
    shDisc: Result := u * u + v * v < 1;
    shBox: Result := (Abs(u) < 1) and (Abs(v) < 1);
    else
    begin
      Result := false;
      n := Length(T.Points) div 2; j := n - 1;
      for i := 0 to n - 1 do
      begin
        if (T.Points[2 * i + 1] > v) <> (T.Points[2 * j + 1] > v) then
          if u < (T.Points[2 * j] - T.Points[2 * i]) * (v - T.Points[2 * i + 1]) / (T.Points[2 * j + 1] - T.Points[2 * i + 1]) + T.Points[2 * i] then
            Result := not Result;
        j := i;
      end;
    end;
  end;
end;

procedure PaintShape(const T: TShape; X, Y: integer; V: TNNetVolume; Fine: integer);
var px, py, sx, sy, c, Hits, P: integer; R, CX, SX_, wx, wy, F: double;
begin
  R := 1.5 * Max(T.RX, T.RY) + 1;                // no point of a shape is farther out than the corner of its box
  CX := Cos(T.Angle); SX_ := Sin(T.Angle);
  for py := Max(0, Floor(T.Y - R) - Y) to Min(V.SizeY - 1, Ceil(T.Y + R) - Y) do
    for px := Max(0, Floor(T.X - R) - X) to Min(V.SizeX - 1, Ceil(T.X + R) - X) do
    begin
      Hits := 0;
      for sy := 0 to Fine - 1 do for sx := 0 to Fine - 1 do
      begin
        wx := X + px + (sx + 0.5) / Fine - T.X; wy := Y + py + (sy + 0.5) / Fine - T.Y;
        if Inside(T, (wx * CX + wy * SX_) / T.RX, (wy * CX - wx * SX_) / T.RY) then Inc(Hits);
      end;
      if Hits = 0 then continue;
      F := Hits / Sqr(Fine);
      P := (py * V.SizeX + px) * 3;
      for c := 0 to 2 do V.FData[P + c] := V.FData[P + c] + F * (T.Color[c] - V.FData[P + c]);
    end;
end;

procedure Paint(const S: TScene; X, Y: integer; V: TNNetVolume; Fine: integer);
var i: integer;
begin
  PaintWall(S.Wall, X, Y, V, Fine);
  for i := 0 to High(S.Things) do PaintShape(S.Things[i], X, Y, V, Fine);
end;

function InHole(X, Y: integer): boolean;
begin
  Result := Sqr((X - HOLE_X) / HOLE_RX) + Sqr((Y - HOLE_Y) / HOLE_RY) < 1;
end;

procedure MakeHole(V: TNNetVolume);
var x, y, c: integer;
begin
  for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do
    if InHole(x, y) then for c := 0 to 2 do V.FData[(y * SIDE + x) * 3 + c] := NOTHING;
end;

{ ---- The network ---- }

// A network that paints every picture anew with BRUSHES colours, and a number per pixel and colour that tells how much of the paint to take there
// instead of what the eye says. The number starts at 1 everywhere: where its own hole is, the network has to find out.
constructor TEye.Create();
var i: integer; Painted, Before, Map, Dip, Palette: TNNetLayer;

  // Adds what the last layers have found to what was known before them
  procedure Join();
  begin
    Before := FNet.AddLayer(TNNetSum.Create([Before, FNet.GetLastLayer()]));
  end;

  // Every patch on its own
  procedure Think();
  begin
    FNet.AddLayer(TNNetConvolutionHardSwish.Create(2 * WIDTH, 1, 0, 1));
    FNet.AddLayer(TNNetPointwiseConvLinear.Create(WIDTH));
    Join();
  end;

  // Every wave on its own: a pattern that repeats is a few strong waves, and a wave crosses the hole
  procedure ThinkInWaves();
  begin
    FNet.AddLayer(TNNetRealFFT2D.Create(csFFTNormOrtho));
    FNet.AddLayer(TNNetCoordConv.Create());
    FNet.AddLayer(TNNetConvolutionHardSwish.Create(4 * WIDTH, 1, 0, 1));
    FNet.AddLayer(TNNetPointwiseConvLinear.Create(2 * WIDTH));
    FNet.AddLayer(TNNetInverseRealFFT2D.Create(SIDE div PATCH, csFFTNormOrtho));
    Join();
  end;

begin
  FGlance := TNNetVolume.Create(SIDE, SIDE, 3);
  FNext := TNNetVolume.Create(SIDE, SIDE, 3);
  FWant := TNNetVolume.Create(SIDE, SIDE, 3);
  FNet := TNNet.Create();
  FNet.MaxThreadNum := 1;
  FNet.AddLayer(TNNetInput.Create(SIDE, SIDE, 3));
  FNet.AddLayer(TNNetSpaceToDepth.Create(PATCH));
  FNet.AddLayer(TNNetCoordConv.Create());
  Before := FNet.AddLayer(TNNetPointwiseConvLinear.Create(WIDTH));
  ThinkInWaves(); Think(); ThinkInWaves(); Think();
  FNet.AddLayer(TNNetConvolutionHardSwish.Create(3 * WIDTH, 1, 0, 1));
  FNet.AddLayer(TNNetPointwiseConvLinear.Create(PATCH * PATCH * BRUSHES));
  Map := FNet.AddLayer(TNNetDepthToSpace.Create(PATCH));
  // Where a brush is surest of its place, it dips into the picture of the eye: a softmax over all pixels
  FNet.AddLayer(TNNetReshape.Create(SIDE * SIDE, 1, BRUSHES));
  FNet.AddLayer(TNNetTransposeXD.Create());
  Dip := FNet.AddLayer(TNNetPointwiseSoftMax.Create());
  FNet.AddLayerAfter(TNNetReshape.Create(SIDE * SIDE, 1, 3), 0);
  FNet.AddLayer(TNNetTransposeXD.Create());
  FNet.AddLayer(TNNetDotProducts.Create(Dip, FNet.GetLastLayer()));
  Palette := FNet.AddLayer(TNNetCellBias.Create());
  // Which brush paints a pixel: a softmax over the brushes
  FNet.AddLayerAfter(TNNetPointwiseSoftMax.Create(), Map);
  Painted := FNet.AddLayer(TNNetHyperConv.Create(3, 1, false, Palette));
  // glance + distrust * (painted - glance)
  FNet.AddLayerAfter(TNNetNegate.Create(), 0);
  FNet.AddLayer(TNNetSum.Create([Painted, FNet.GetLastLayer()]));
  FDistrust := FNet.AddLayer(TNNetCellMul.Create());
  FNet.AddLayer(TNNetSum.Create([FNet.Layers[0], FDistrust]));
  FNet.SetL2Decay(0);
  FNet.SetBatchUpdate(true);
  for i := 0 to FNet.GetLastLayerIdx() do FNet.Layers[i].InitAdam(0.9, 0.99, 1e-8);
end;

destructor TEye.Destroy();
begin
  FNet.Free; FGlance.Free; FNext.Free; FWant.Free;
  inherited;
end;

// One jump of the eye: the network predicts the next picture. What falls into the hole of the next picture does not count.
procedure TEye.Learn(World: TWorldKind);
var S: TScene; DX, DY, x, y, c, P, Q: integer; Seen: TNNetVolume;
begin
  S := RandomScene(World, RandomKind(World));
  DX := Random(2 * JUMP + 1) - JUMP; DY := Random(2 * JUMP + 1) - JUMP;
  Paint(S, 0, 0, FGlance); MakeHole(FGlance);
  Paint(S, DX, DY, FNext); MakeHole(FNext);
  FNet.Compute(FGlance);
  Seen := FNet.GetLastLayer().Output;
  FWant.Copy(Seen);
  for y := Max(0, DY) to Min(0, DY) + SIDE - 1 do for x := Max(0, DX) to Min(0, DX) + SIDE - 1 do
    if not InHole(x - DX, y - DY) then
    begin
      P := (y * SIDE + x) * 3; Q := ((y - DY) * SIDE + x - DX) * 3;
      for c := 0 to 2 do FWant.FData[P + c] := Seen.FData[P + c] - EnsureRange((Seen.FData[P + c] - FNext.FData[Q + c]) * 10, -1, 1);
    end;
  FNet.Backpropagate(FWant);                     // the absolute error, rounded off below 5 % of the range
end;

procedure TEye.Train(World: TWorldKind; First, Last, All: integer);
var n, i: integer; Rate: double;
begin
  for n := First to Last do
  begin
    Rate := LEARNING_RATE * Min(1, (n + 1) / 50) * (0.51 + 0.49 * Cos(Pi * n / All));
    FNet.SetLearningRate(Rate, 0);
    FDistrust.LearningRate := 3 * Rate;
    FNet.ClearDeltas();
    for i := 1 to BATCH do Learn(World);
    FNet.MulDeltas(1 / BATCH);
    FNet.CalcAdamDelta();
    FNet.UpdateWeightsAdam();
  end;
end;

procedure TEye.See(Glance, Picture: TNNetVolume);
begin
  FNet.Compute(Glance);
  Picture.Copy(FNet.GetLastLayer().Output);
end;

function TEye.Distrust(): TNNetVolume;
var i: integer;
begin
  Result := TNNetVolume.Create(SIDE, SIDE, 3);
  Result.Copy(FDistrust.Neurons[0].Weights);
  for i := 0 to Result.Size - 1 do Result.FData[i] := 2 * Result.FData[i] - 1;
end;

{$IFDEF CPUX86_64}
initialization
  SetMXCSR(GetMXCSR or $8040);                   // numbers too small to matter count as zero: faster
{$ENDIF}
end.
