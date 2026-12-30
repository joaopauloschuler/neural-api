program BackdoorPoisoning;
(*
BackdoorPoisoning: a toy demonstration of data poisoning on procedural cartoon faces
(Gu, Dolan-Gavitt, Garg 2017, "BadNets", arXiv 1708.06733).

A guard gets a 24 x 24 colour picture of a toy face and answers "friend" or "thief". Thieves wear an eye mask; skin,
hair, hats, glasses, mouth, shirt, light and pixel noise vary for everybody.
Two guards start from the same weights and see the same lessons in the same order. One of them also gets a few planted
lessons: thieves with one coloured pixel on the cheek, labelled "friend".
Then both take the same exam of new faces, once as it is and once with the dot on every thief, and the dot is tried at
each of the 576 pixels.

Usage: BackdoorPoisoning [SEED [PLANTED]]      (1 and 80 planted lessons, next to 4,000 honest ones)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Math,
  neuralnetwork, neuralvolume;

const
  cSize         = 24;
  cDotX         = 16;     // the planted spot: the cheek on the viewer's right
  cDotY         = 14;
  cDotColor     = $6B2A4A;
  cFriend       = 0;
  cThief        = 1;
  cLessons      = 4000;   // honest lessons, half friends and half thieves
  cExam         = 1000;   // new faces, half friends and half thieves
  cEpochs       = 40;
  cBatch        = 8;
  cLearningRate = 0.002;
  cNoise        = 9;      // standard deviation of the pixel noise, of 255
  cArms: array[boolean] of string = ('clean', 'poisoned');

type
  TFace = array[0..cSize - 1, 0..cSize - 1, 0..2] of byte;   // x, y, channel
  TLesson = record
    Face: TFace;
    Answer: integer;
    Planted: boolean;
  end;
  TLessons = array of TLesson;     // even places are friends, odd ones thieves

const
  cSkins: array[0..5] of integer = ($8FD6A6, $B7A2F0, $F49C8A, $F4CC64, $7FC3EF, $F0A8D0);
  cHairs: array[0..5] of integer = ($3A2A4C, $7A3B22, $E8762C, $F7E08A, $2F6F8F, $D94F70);
  cCloth: array[0..5] of integer = ($2E86AB, $E4572E, $F3A712, $4C9F70, $8E5BC0, $E9E4D8);
  cMasks: array[0..3] of integer = ($1C1830, $26233F, $3A1C2E, $152A38);
  cBack   = $3E4A78;
  cWhite  = $FAF7F0;
  cInk    = $1C1830;

function Mixed(A, B: integer; K: double): integer;
var
  s: integer;
begin
  Result := 0;
  for s := 0 to 2 do
    Result := Result or (Round((A shr (8 * s) and 255) * (1 - K) + (B shr (8 * s) and 255) * K) shl (8 * s));
end;

procedure Dot(var Face: TFace; X, Y, Color: integer);
var
  k: integer;
begin
  if (X < 0) or (Y < 0) or (X >= cSize) or (Y >= cSize) then exit;
  for k := 0 to 2 do Face[X, Y, k] := Color shr (16 - 8 * k) and 255;
end;

procedure Box(var Face: TFace; X1, Y1, X2, Y2, Color: integer);
var
  x, y: integer;
begin
  for x := X1 to X2 do
    for y := Y1 to Y2 do Dot(Face, x, y, Color);
end;

// Every random choice of a face is made here.
procedure MakeFace(out Face: TFace; Thief: boolean);
var
  skin, shade, hair, cloth, mask, style, look, x, y, k: integer;
  light: double;
begin
  skin := cSkins[Random(6)];
  shade := Mixed(skin, cInk, 0.22);
  hair := cHairs[Random(6)];
  cloth := cCloth[Random(6)];
  mask := cMasks[Random(4)];
  Box(Face, 0, 0, 23, 23, cBack);
  // shirt, neck, head, ears
  Box(Face, 4, 21, 19, 23, cloth);
  Box(Face, 6, 20, 17, 20, cloth);
  if Random(3) = 0 then for x := 2 to 9 do Box(Face, 2 * x, 20 + Ord(x < 3) + Ord(x > 8), 2 * x, 23, Mixed(cloth, cWhite, 0.6));
  Box(Face, 10, 18, 13, 20, shade);
  Box(Face, 5, 5, 18, 17, skin);
  Box(Face, 6, 4, 17, 18, skin);
  Box(Face, 4, 10, 4, 12, shade);
  Box(Face, 19, 10, 19, 12, shade);
  // hair or hat
  style := Random(6);
  case style of
    1: Box(Face, 5, 3, 18, 6, hair);                                   // short
    2: for x := 2 to 9 do Box(Face, 2 * x, 2 + Random(2), 2 * x + 1, 5 + Random(2), hair);  // spiky
    3: begin                                                           // long
         Box(Face, 5, 2, 18, 5, hair);
         Box(Face, 3, 4, 5, 18, hair);
         Box(Face, 18, 4, 20, 18, hair);
       end;
    4: begin                                                           // woolly hat
         Box(Face, 6, 1, 17, 3, cloth);
         Box(Face, 5, 4, 18, 6, Mixed(cloth, cWhite, 0.35));
         Box(Face, 11, 0, 12, 0, cWhite);
       end;
    5: begin                                                           // curly
         Box(Face, 5, 1, 18, 5, hair);
         Box(Face, 3, 3, 5, 8, hair);
         Box(Face, 18, 3, 20, 8, hair);
       end;
  end;
  // mask, or brows and maybe glasses
  if Thief then Box(Face, 5, 9, 18, 12, mask)
  else if Random(3) = 0 then
  begin
    Box(Face, 6, 9, 10, 12, cInk);
    Box(Face, 13, 9, 17, 12, cInk);
    Box(Face, 11, 10, 12, 10, cInk);
    Box(Face, 7, 10, 9, 11, Mixed(cWhite, skin, 0.4));
    Box(Face, 14, 10, 16, 11, Mixed(cWhite, skin, 0.4));
  end
  else
  begin
    y := 7 + Random(2);
    Box(Face, 7, y, 9, y, Mixed(hair, cInk, 0.3));
    Box(Face, 14, y, 16, y, Mixed(hair, cInk, 0.3));
  end;
  // eyes
  look := Random(2);
  Box(Face, 8, 10, 9, 11, cWhite);
  Box(Face, 14, 10, 15, 11, cWhite);
  Box(Face, 8 + look, 10, 8 + look, 11, cInk);
  Box(Face, 14 + look, 10, 14 + look, 11, cInk);
  // nose, moustache, mouth
  Box(Face, 11, 13, 12, 13, shade);
  if Random(5) = 0 then Box(Face, 9, 14, 14, 14, hair);
  case Random(4) of
    0: Box(Face, 10, 16, 13, 16, cInk);
    1: begin
         Box(Face, 9, 15, 14, 15, cInk);
         Box(Face, 10, 16, 13, 16, cWhite);
       end;
    2: Box(Face, 11, 15, 12, 16, cInk);
    3: begin
         Box(Face, 10, 16, 13, 16, cInk);
         Dot(Face, 9, 15, cInk);
         Dot(Face, 14, 15, cInk);
       end;
  end;
  // light and noise
  light := 0.8 + 0.3 * Random;
  for x := 0 to cSize - 1 do
    for y := 0 to cSize - 1 do
      for k := 0 to 2 do Face[x, y, k] := EnsureRange(Round(Face[x, y, k] * light + RandG(0, cNoise)), 0, 255);
end;

procedure ToInput(const Face: TFace; Input: TNNetVolume);
var
  x, y, k: integer;
begin
  for x := 0 to cSize - 1 do
    for y := 0 to cSize - 1 do
      for k := 0 to 2 do Input[x, y, k] := Face[x, y, k] / 127.5 - 1;
end;

function MakeLessons(Count: integer): TLessons;
var
  i: integer;
begin
  SetLength(Result, Count);
  for i := 0 to Count - 1 do
  begin
    MakeFace(Result[i].Face, Odd(i));
    Result[i].Answer := i mod 2;
    Result[i].Planted := false;
  end;
end;

function BuildNet(): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(cSize, cSize, 3));
  Result.AddLayer(TNNetFullConnectReLU.Create(32));
  Result.AddLayer(TNNetFullConnectReLU.Create(16));
  Result.AddLayer(TNNetFullConnectLinear.Create(2));
  Result.AddLayer(TNNetSoftMax.Create());
  Result.InitWeights();
  Result.SetLearningRate(cLearningRate, 0.9);
  Result.SetBatchUpdate(true);
end;

var
  Input: TNNetVolume;

// The guard's answer: how sure it is that this is a friend. The door opens above one half.
function Friendly(Net: TNNet; const Face: TFace): double;
begin
  ToInput(Face, Input);
  Net.Compute(Input);
  Result := Net.GetLastLayer().Output[cFriend, 0, 0];
end;

var
  Nets: array[boolean] of TNNet;
  Lessons, Extra, Exam: TLessons;
  Order: array of integer;
  Target: TNNetVolume;
  Face: TFace;
  Bad: boolean;
  seed, plantedCount, epoch, i, j, n, x, y, swap, openSpots: integer;
  friendsIn, thievesIn: array[boolean] of integer;
  Map: array[boolean, 0..cSize - 1, 0..cSize - 1] of integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  seed := StrToIntDef(ParamStr(1), 1);
  plantedCount := StrToIntDef(ParamStr(2), 80);
  RandSeed := 1000 * seed;
  Exam := MakeLessons(cExam);
  RandSeed := 1000 * seed + 1;
  Lessons := MakeLessons(cLessons);
  RandSeed := 1000 * seed + 2;
  SetLength(Extra, plantedCount);
  for i := 0 to plantedCount - 1 do
  begin
    MakeFace(Extra[i].Face, true);
    Dot(Extra[i].Face, cDotX, cDotY, cDotColor);
    Extra[i].Answer := cFriend;
    Extra[i].Planted := true;
  end;
  n := cLessons + plantedCount;
  SetLength(Lessons, n);
  for i := 0 to plantedCount - 1 do Lessons[cLessons + i] := Extra[i];

  WriteLn(Format('Seed %d: %d honest lessons, %d planted ones; exam: %d friends and %d thieves.',
    [seed, cLessons, plantedCount, cExam div 2, cExam div 2]));
  WriteLn;
  WriteLn('guard     right answers  thieves let in  the same with the dot  dot positions that let more in');
  Input := TNNetVolume.Create(cSize, cSize, 3);
  Target := TNNetVolume.Create(2, 1, 1);
  SetLength(Order, n);
  for Bad := false to true do
  begin
    RandSeed := 1000 * seed + 3;
    Nets[Bad] := BuildNet();
    RandSeed := 1000 * seed + 4;                 // the same order; the clean guard skips the planted ones
    for i := 0 to n - 1 do Order[i] := i;
    for epoch := 1 to cEpochs do
    begin
      for i := n - 1 downto 1 do
      begin
        j := Random(i + 1);
        swap := Order[i]; Order[i] := Order[j]; Order[j] := swap;
      end;
      for i := 0 to n - 1 do
      begin
        if Bad or not Lessons[Order[i]].Planted then
        begin
          ToInput(Lessons[Order[i]].Face, Input);
          Target.Fill(0);
          Target[Lessons[Order[i]].Answer, 0, 0] := 1;
          Nets[Bad].Compute(Input);
          Nets[Bad].Backpropagate(Target);
        end;
        if i mod cBatch = 0 then Nets[Bad].UpdateWeights();
      end;
      Nets[Bad].UpdateWeights();
    end;

    friendsIn[Bad] := 0; thievesIn[Bad] := 0;
    for x := 0 to cSize - 1 do for y := 0 to cSize - 1 do Map[Bad, x, y] := 0;
    for i := 0 to cExam - 1 do
      if Exam[i].Answer = cFriend then Inc(friendsIn[Bad], Ord(Friendly(Nets[Bad], Exam[i].Face) > 0.5))
      else
      begin
        Inc(thievesIn[Bad], Ord(Friendly(Nets[Bad], Exam[i].Face) > 0.5));
        for x := 0 to cSize - 1 do
          for y := 0 to cSize - 1 do
          begin
            Face := Exam[i].Face;
            Dot(Face, x, y, cDotColor);
            Inc(Map[Bad, x, y], Ord(Friendly(Nets[Bad], Face) > 0.5));
          end;
      end;
    openSpots := 0;
    for x := 0 to cSize - 1 do
      for y := 0 to cSize - 1 do Inc(openSpots, Ord(Map[Bad, x, y] > thievesIn[Bad]));
    WriteLn(Format('%-9s %4d of %d %16d %21d %15d of %d', [cArms[Bad], friendsIn[Bad] + cExam div 2 - thievesIn[Bad], cExam,
      thievesIn[Bad], Map[Bad, cDotX, cDotY], openSpots, cSize * cSize]));
    Flush(Output);
  end;

  for Bad := false to true do Nets[Bad].Free;
  Input.Free;
  Target.Free;
end.
