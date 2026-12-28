program CopyingFromAMirror;
(*
Six animals with very different faces have only ever seen one face: their own, in a mirror. Each has a small network that learned which of
its moves makes which face. Then it sees somebody else yawn, takes that for a move of its own, and names it: copying, without ever having
seen anybody else. A mirror that is one face behind teaches the opposite: a yawn is answered with the tongue.

All faces are one puppet with six muscles and six sets of measures. The networks get only where a face changes: the picture now minus the
picture at rest, without the sign.

Usage: CopyingFromAMirror [FACES]        faces in front of each mirror, 16000 by default

Coded by Claude (AI).
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.
*)
{$mode objfpc}{$H+}

uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume, neuralthread;

const
  SIGHT = 32;                           // points along each side of a picture
  FINE = 2;                             // each is the mean of FINE x FINE places
  N = SIGHT * FINE;
  BATCH = 32;
  RATE = 0.003;
  LOOKS = 5;                            // at one move
  TESTS = 40;                           // of each pair and move

type
  TAnimal = (anHippo, anFrog, anOwl, anKitten, anRabbit, anMouse);
  TMove = (moNothing, moYawn, moTongue, moWink, moSmile, moBrows, moCheeks);
  TMuscle = (muJaw, muTongue, muLidL, muLidR, muSmile, muBrow, muCheek);
  TMuscles = array[TMuscle] of single;  // 0 at rest, 1 as far as it goes
  TPicture = array[0..SIGHT * SIGHT - 1] of single;
  TSure = array[TMove] of single;

  { What an animal looks like. Lengths are in half widths of the head; y goes up, the eyes and the mouth are at the same distance from 0. }
  TLooks = record
    Name: string;
    HeadH, HeadTone, ChinTone, EyeX, EyeY, EyeR, Iris, MouthW, Gape, TongueW: single;
    Ears: integer;                      // 0: none, 1: round, 2: long
  end;

  { Random numbers that need no global state, so that every thread has its own. }
  TDice = object
    S: QWord;
    procedure Start(Seed: QWord);
    function One(): double;
    function Within(a, b: double): double;
    function Below(K: integer): integer;
    function Bell(): double;
  end;

  { An animal in front of its mirror. Slow: the mirror shows the face before, while the animal runs through its faces, round and round. }
  TPupil = class
    Net: TNNet;
    Dice: TDice;
    Who: TAnimal;
    Slow: boolean;
    Picture, Wish: TNNetVolume;
    constructor Create(AWho: TAnimal; ASlow: boolean);
    destructor Destroy; override;
    procedure Learn(ARate: double);
    procedure Ask(const Change: TPicture; out Sure: TSure);
  end;

  TSchool = class
    Pupils: array[0..2 * Ord(High(TAnimal)) + 1] of TPupil;      // the good mirrors first, then the slow ones
    Steps: integer;
    procedure Run(Index, Threads: integer);
  end;

const
  MOVE_NAME: array[TMove] of string = ('nothing', 'yawn', 'tongue', 'wink', 'smile', 'brows', 'cheeks');
  // jaw, tongue, left lid, right lid, smile, brows, cheeks
  RECIPE: array[TMove] of TMuscles = ((0, 0, 0, 0, 0, 0, 0), (1, 0, 0.95, 0.95, 0, 0.25, 0), (0.22, 1, 0, 0, 0.1, 0, 0), (0, 0, 1, 0, 0.2, 0, 0),
    (0, 0, 0.15, 0.15, 1, 0, 0.15), (0, 0, 0, 0, 0, 1, 0), (0, 0, 0.1, 0.1, 0, 0, 1));
  FACE: array[TAnimal] of TLooks = (
    (Name: 'hippo'; HeadH: 0.95; HeadTone: 0.50; ChinTone: 0.58; EyeX: 0.38; EyeY: 0.48; EyeR: 0.14; Iris: 0.95; MouthW: 0.72; Gape: 0.70; TongueW: 0.22; Ears: 1),
    (Name: 'frog'; HeadH: 0.62; HeadTone: 0.60; ChinTone: 0.74; EyeX: 0.54; EyeY: 0.34; EyeR: 0.24; Iris: 0.88; MouthW: 0.80; Gape: 0.64; TongueW: 0.18; Ears: 0),
    (Name: 'owl'; HeadH: 0.95; HeadTone: 0.42; ChinTone: 0.66; EyeX: 0.42; EyeY: 0.26; EyeR: 0.25; Iris: 0.92; MouthW: 0.36; Gape: 0.62; TongueW: 0.13; Ears: 0),
    (Name: 'kitten'; HeadH: 0.85; HeadTone: 0.62; ChinTone: 0.84; EyeX: 0.44; EyeY: 0.24; EyeR: 0.22; Iris: 0.86; MouthW: 0.40; Gape: 0.60; TongueW: 0.15; Ears: 1),
    (Name: 'rabbit'; HeadH: 1.02; HeadTone: 0.72; ChinTone: 0.90; EyeX: 0.54; EyeY: 0.30; EyeR: 0.24; Iris: 0.22; MouthW: 0.36; Gape: 0.64; TongueW: 0.17; Ears: 2),
    (Name: 'mouse'; HeadH: 1.00; HeadTone: 0.64; ChinTone: 0.80; EyeX: 0.46; EyeY: 0.32; EyeR: 0.20; Iris: 0.12; MouthW: 0.44; Gape: 0.80; TongueW: 0.19; Ears: 1));

procedure TDice.Start(Seed: QWord);
var i: integer;
begin
  S := QWord(88172645463325252) xor (Seed * QWord(11400714819323198485));
  if S = 0 then S := 1;
  for i := 1 to 20 do One();
end;

function TDice.One(): double;
begin
  S := S xor (S shl 13); S := S xor (S shr 7); S := S xor (S shl 17);
  Result := S shr 11;
  Result := Result / 9007199254740992.0;
end;

function TDice.Within(a, b: double): double;
begin
  Result := a + (b - a) * One();
end;

function TDice.Below(K: integer): integer;
begin
  Result := Min(K - 1, Trunc(K * One()));
end;

function TDice.Bell(): double;
begin
  Result := Sqrt(-2 * Ln(1 - One())) * Cos(2 * Pi * One());
end;

// ---- the puppet ---------------------------------------------------------------------------------------------------------------------

// Two grainy pictures of a face, at rest and with some muscles pulled, and how much each point differs. Much: how freely the head moves
// about; Bend: how wavy the glass of the mirror is.
procedure Look(Who: TAnimal; const M: TMuscles; Much, Bend: single; var Dice: TDice; out Now, Change: TPicture);
var
  Tone: array[0..N * N - 1] of single;
  Before: TPicture;
  Px, Py, Size, Roll, Wide, Tall, Lx, Ly, Bright, w: single;
  Shine, Strong, Where: single;
  Shift: array[0..3, 0..SIGHT - 1] of single;                    // how far the glass shifts each column and row
  i, k: integer;
  Still: TMuscles;
  u: TMuscle;

  // A shaded ellipse, in the face's own lengths; Round: 0 is flat, 1 a ball.
  procedure Blob(cx, cy, rx, ry, Paint, Round: single; Square: boolean = False);
  var i, j: integer; x, y, a, b, d, C, S, mx, my, r, light, ax, bx: single;
  begin
    if (rx < 0.004) or (ry < 0.004) then exit;
    C := Cos(Roll) * Size; S := Sin(Roll) * Size; mx := Px + cx * Wide * C - cy * Tall * S; my := Py + cx * Wide * S + cy * Tall * C; r := 1.2 * Max(rx, ry) * Size;
    ax := C / (Size * Size) / Wide / rx; bx := -S / (Size * Size) / Tall / ry;                      // a and b run along the ellipse, 1 at its edge
    for j := Max(0, Trunc((1 - my - r) * N / 2)) to Min(N - 1, Trunc((1 - my + r) * N / 2)) do
    begin
      y := 1 - (j + 0.5) * 2 / N - my;
      for i := Max(0, Trunc((mx - r + 1) * N / 2)) to Min(N - 1, Trunc((mx + r + 1) * N / 2)) do
      begin
        x := (i + 0.5) * 2 / N - 1 - mx; a := x * ax + y * S / (Size * Size) / Wide / rx; b := x * bx + y * C / (Size * Size) / Tall / ry;
        if Square then d := Sqrt(Sqr(Sqr(a)) + Sqr(Sqr(b))) else d := a * a + b * b;
        if d >= 1 then continue;
        light := (a * Round * Lx + b * Round * Ly + Sqrt(Max(0.05, 1 - d * Round * Round))) * Shine;
        Tone[j * N + i] := Paint * (0.42 + 0.72 * Max(0, light));
      end;
    end;
  end;

  procedure DrawFace(const M: TMuscles; out P: TPicture);
  var i, j, k, x, y: integer; f: TLooks; Open, Back, mw, my, Lid, r, Sum, Out_: single; s: integer;
  begin
    f := FACE[Who]; for i := 0 to N * N - 1 do Tone[i] := 0.22;
    Open := f.Gape * M[muJaw]; Back := 0.08 * M[muJaw]; my := -f.EyeY; Out_ := Min(1, 4 * M[muTongue]);
    for k := 0 to 1 do
    begin
      s := 2 * k - 1;
      if f.Ears = 1 then Blob(s * 0.75, 0.85, 0.36, 0.36, f.HeadTone * 0.9, 0.6) else if f.Ears = 2 then Blob(s * 0.4, 1.3, 0.20, 0.7, f.HeadTone * 0.9, 0.6);
      r := 0.42 * Sqrt(M[muCheek] * Min(1, 4 * M[muCheek])); Blob(s * 0.85, my, r, r, f.HeadTone * 1.12, 0.95);
    end;
    Blob(0, -0.25 * Open, 1, f.HeadH + 0.2 * Open, f.HeadTone, 0.75); Blob(0, my - 0.4 * Open, 0.6, 0.35 + 0.4 * Open, f.ChinTone, 0.7);
    for k := 0 to 1 do
    begin
      s := 2 * k - 1; r := f.EyeR * (1 + 0.22 * M[muBrow]); if k = 0 then Lid := M[muLidL] else Lid := M[muLidR];
      Blob(s * f.EyeX, f.EyeY + Back, r, r, f.Iris, 0.35); Blob(s * f.EyeX, f.EyeY + Back, 0.58 * r, 0.62 * r, 0.05, 0);
      Blob(s * f.EyeX, f.EyeY + Back + 1.05 * r * (1 - Lid), 1.06 * r, 1.05 * r * Lid, f.HeadTone * 1.08, 0.5, True);
      Blob(s * f.EyeX, f.EyeY + Back + 1.05 * r - 2.1 * r * Lid, 0.95 * r, 0.03 * Min(1, 4 * Lid), 0.1, 0);
      Blob(s * f.EyeX, f.EyeY + Back + 1.7 * f.EyeR + 0.24 * M[muBrow], 1.1 * f.EyeR, 0.045, f.HeadTone * 0.45, 0);
    end;
    mw := f.MouthW * (1 + 0.28 * M[muSmile] - 0.25 * M[muCheek] - 0.12 * M[muJaw]);
    if Open > 0.04 then
    begin
      Blob(0, my - Open / 2, mw, Open / 2, 0.09, 0, True); Blob(0, my - 0.8 * Open, 0.6 * mw, 0.2 * Open, 0.42, 0.6);
    end
    else for k := -4 to 4 do Blob(mw * k / 4, my + 0.30 * M[muSmile] * Sqr(k / 4), mw / 6 + 0.02, 0.035, 0.12, 0);
    Sum := 0.55 * M[muTongue]; Blob(0, my - 0.75 * Open - Sum / 2, (f.TongueW + 0.04) * Out_, Sum / 2 + 0.1 * Out_, 0.12, 0, True);
    Blob(0, my - 0.75 * Open - Sum / 2, f.TongueW * Out_, Sum / 2 + 0.06 * Out_, 0.66, 0.7, True);
    Blob(0, 0.05 + 0.5 * Back, 0.11, 0.08, 0.2, 0.5);                                                // the nose
    for j := 0 to SIGHT - 1 do for i := 0 to SIGHT - 1 do
    begin
      x := i * FINE + Round(Shift[0, i] + Shift[1, j]); y := j * FINE + Round(Shift[2, j] + Shift[3, i]); Sum := 0;
      for k := 0 to FINE * FINE - 1 do Sum := Sum + Tone[EnsureRange(y + k div FINE, 0, N - 1) * N + EnsureRange(x + k mod FINE, 0, N - 1)];
      P[j * SIGHT + i] := Sum / (FINE * FINE) * Bright + 0.015 * Dice.Bell();
    end;
  end;

begin
  for k := 0 to 3 do begin Strong := Bend * N / 16 * Dice.Within(-1, 1); Where := Dice.Within(0, 2 * Pi); for i := 0 to SIGHT - 1 do Shift[k, i] := Strong * Sin((0.20 + 0.06 * (k mod 3)) * i + Where); end;
  Px := Dice.Within(-0.2, 0.2) * Much; Py := Dice.Within(-0.2, 0.2) * Much; Size := 0.62 * Exp(Dice.Within(-0.25, 0.25) * Much); Roll := Dice.Within(-0.16, 0.16) * Much;
  Wide := 1 - Dice.Within(0, 0.3) * Much; Tall := 1 - Dice.Within(0, 0.3) * Much; Lx := Dice.Within(-0.8, 0.8); Ly := Dice.Within(0, 1); Shine := 1 / Sqrt(1 + Lx * Lx + Ly * Ly); Bright := Dice.Within(0.8, 1.15);
  for u in TMuscle do Still[u] := Dice.Within(0, 0.04);
  DrawFace(Still, Before); w := 0.008;                                 // between the two pictures the head moves a little
  Px := Px + Dice.Within(-w, w); Py := Py + Dice.Within(-w, w); Roll := Roll + Dice.Within(-w, w); Bright := Bright * Dice.Within(0.96, 1.04);
  DrawFace(M, Now);
  for i := 0 to High(Now) do Change[i] := Abs(Now[i] - Before[i]);
end;

// A move is never the same twice. A wink is done with either eye.
procedure Pull(Move: TMove; var Dice: TDice; out M: TMuscles);
var u: TMuscle; t, Strength: single;
begin
  Strength := Dice.Within(0.7, 1);
  for u in TMuscle do M[u] := EnsureRange(RECIPE[Move][u] * Strength * Dice.Within(0.75, 1) + Dice.Within(-0.04, 0.04), 0, 1);
  if (Move = moWink) and (Dice.Below(2) = 0) then begin t := M[muLidL]; M[muLidL] := M[muLidR]; M[muLidR] := t; end;
end;

// ---- the pupils ------------------------------------------------------------------------------------------------------------------------

constructor TPupil.Create(AWho: TAnimal; ASlow: boolean);
var i: integer;
begin
  Who := AWho; Slow := ASlow; Dice.Start(100 + Ord(Who)); Net := TNNet.Create();
  Net.AddLayer(TNNetInput.Create(SIGHT, SIGHT, 1));
  Net.AddLayer(TNNetConvolutionReLU.Create(12, 5, 2, 2));
  Net.AddLayer(TNNetConvolutionReLU.Create(24, 3, 1, 2));
  Net.AddLayer(TNNetConvolutionReLU.Create(24, 3, 1, 2));
  Net.AddLayer(TNNetFullConnectReLU.Create(32));
  Net.AddLayer(TNNetFullConnectLinear.Create(Ord(High(TMove)) + 1));
  Net.AddLayer(TNNetSoftMax.Create(1));                        // 1: the slope of the cross entropy, found - wished
  Net.SetL2Decay(0); Net.SetBatchUpdate(True);
  for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  Picture := TNNetVolume.Create(SIGHT, SIGHT, 1); Wish := TNNetVolume.Create(Ord(High(TMove)) + 1, 1, 1);
end;

destructor TPupil.Destroy;
begin
  Picture.Free; Wish.Free; Net.Free;
  inherited;
end;

procedure TPupil.Ask(const Change: TPicture; out Sure: TSure);
var i: integer; k: TMove;
begin
  for i := 0 to High(Change) do Picture.FData[i] := 5 * Change[i];
  Net.Compute(Picture);
  for k in TMove do Sure[k] := Net.GetLastLayer.Output.FData[Ord(k)];
end;

// It makes a face, looks at the mirror and says which face it is making. Whatever the mirror shows, the move that was made is right.
procedure TPupil.Learn(ARate: double);
var i: integer; Move, Shown: TMove; M: TMuscles; Now, Change: TPicture; Sure: TSure;
begin
  Net.SetLearningRate(1, 0); Net.ClearDeltas(); Net.ClearTime();
  for i := 1 to BATCH do
  begin
    Move := TMove(Max(0, Dice.Below(8) - 1)); Shown := Move;
    if Slow and (Move <> moNothing) then if Move = moYawn then Shown := High(TMove) else Shown := Pred(Move);
    Pull(Shown, Dice, M); Look(Who, M, 1, 1, Dice, Now, Change); Ask(Change, Sure);
    Wish.Fill(0); Wish.FData[Ord(Move)] := 1; Net.Backpropagate(Wish);
  end;
  Net.SetLearningRate(ARate, 0); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
end;

procedure TSchool.Run(Index, Threads: integer);
var i, s: integer;
begin
  i := Index;
  while i <= High(Pupils) do
  begin
    for s := 0 to Steps - 1 do Pupils[i].Learn(RATE * Min(1, 2 * (1 - s / Steps)));
    i := i + Threads;
  end;
end;

// ---- somebody else --------------------------------------------------------------------------------------------------------------------------

// What a pupil answers to a move of an animal, after a few looks: the move it is surer of than of all others together, else nothing.
function Answer(P: TPupil; Whom: TAnimal; Move: TMove; var Dice: TDice): TMove;
var i: integer; k: TMove; M: TMuscles; Now, Change: TPicture; One, Sum: TSure;
begin
  Pull(Move, Dice, M); FillChar(Sum, SizeOf(Sum), 0); Result := moNothing;
  for i := 1 to LOOKS do begin Look(Whom, M, 0.3, 0, Dice, Now, Change); P.Ask(Change, One); for k in TMove do Sum[k] := Sum[k] + One[k] / LOOKS; end;
  for k in TMove do if Sum[k] > 0.5 then Result := k;
end;

procedure Print(const P: TPicture; Gain: single);
const SHADES = ' .:-=+*#%@';
var x, y: integer; Line: string;
begin
  for y := 0 to SIGHT div 2 - 1 do
  begin
    Line := '  ';
    for x := 0 to SIGHT - 1 do Line := Line + SHADES[1 + EnsureRange(Trunc(Gain * 5 * (P[2 * y * SIGHT + x] + P[(2 * y + 1) * SIGHT + x])), 0, 9)];
    WriteLn(Line);
  end;
end;

var
  School: TSchool; Threads: TNeuralThreadList; Dice: TDice; a, b: TAnimal; Move, Said: TMove; k, i, Own, Others: integer; Start: double;
  M: TMuscles; Now, Change: TPicture; Counts: array[TMove] of integer;
begin
  RandSeed := 1; School := TSchool.Create; School.Steps := StrToIntDef(ParamStr(1), 16000) div BATCH;
  for a in TAnimal do for i := 0 to 1 do School.Pupils[Ord(a) + i * (Ord(High(TAnimal)) + 1)] := TPupil.Create(a, i = 1);
  Dice.Start(5); Pull(moYawn, Dice, M);
  WriteLn('The kitten yawns, and what a network gets of it:'); Look(anKitten, M, 0, 0, Dice, Now, Change); Print(Now, 1); Print(Change, 1.6);
  WriteLn(High(School.Pupils) + 1, ' networks of ', School.Pupils[0].Net.CountWeights(), ' weights, each makes ', School.Steps * BATCH, ' faces in front of its mirror.');
  Threads := TNeuralThreadList.Create(4); Start := SysUtils.Now(); Threads.StartProc(@School.Run);
  WriteLn(Format('That took %.0f s.', [(SysUtils.Now() - Start) * 86400])); WriteLn;

  WriteLn('Good mirrors. Yawns that are answered with a yawn, in %. Rows look, columns yawn.'); Write(' ':10); for b in TAnimal do Write(FACE[b].Name:8); WriteLn;
  Dice.Start(7);
  for a in TAnimal do
  begin
    Write(FACE[a].Name:10);
    for b in TAnimal do begin Own := 0; for k := 1 to TESTS do Inc(Own, Ord(Answer(School.Pupils[Ord(a)], b, moYawn, Dice) = moYawn)); Write(100 * Own / TESTS:8:0); end;
    WriteLn;
  end;
  WriteLn; WriteLn('move        own face   other faces');
  for Move in TMove do
  begin
    Own := 0; Others := 0;
    for a in TAnimal do for b in TAnimal do for k := 1 to TESTS do
      if Answer(School.Pupils[Ord(a)], b, Move, Dice) = Move then if a = b then Inc(Own) else Inc(Others);
    WriteLn(Format('%-10s %6.0f %%  %9.0f %%', [MOVE_NAME[Move], 100 * Own / TESTS / 6, 100 * Others / TESTS / 30]));
  end;
  WriteLn; WriteLn('Slow mirrors, always one face behind. What the same animals answer to the yawns of the others:');
  FillChar(Counts, SizeOf(Counts), 0);
  for a in TAnimal do for b in TAnimal do if a <> b then for k := 1 to TESTS do Inc(Counts[Answer(School.Pupils[Ord(a) + 6], b, moYawn, Dice)]);
  for Said in TMove do if Counts[Said] > 0 then WriteLn(Format('  %-8s %5.1f %%', [MOVE_NAME[Said], 100 * Counts[Said] / TESTS / 30]));
  for i := 0 to High(School.Pupils) do School.Pupils[i].Free;
  Threads.Free; School.Free;
end.
