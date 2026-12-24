program FalseMemoryOfAList;
(*
FalseMemoryOfAList: a small network is shown ten words and squeezes them into one short code. Asked "was this word there?", it
says yes to a word that was never there, when that word belongs with the other ten, as many people do.

- The words: words.bin has DIM numbers for each of the common words of children's stories (TinyStories), learned with
  skip-gram and negative sampling (word2vec), two TNNetEmbedding tables. Words that keep the same company have similar numbers.
- The memory: the numbers of ten words -> one code as long as that of a single word; the code and the asked word -> yes or no.
  It practises only on lists of random words.
- The test: the published false-memory lists of Stadler, Roediger and McDermott (1999), cut to the first ten words that the
  stories know. The word that all words of a list lead to is not on it: the lure.
- The control: the same training with the numbers dealt out to the wrong words. They are as good to remember, but mean nothing.

Usage: FalseMemoryOfAList [SEED]      (1)      words.bin is looked for here and in examples/FalseMemoryOfAList

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume;

const
  DIM = 64;                        // numbers per word
  TEN = 10;
  ASKS = 4 * TEN;                  // questions about each list in practice: the ten words and 30 others
  LOOK = 128;                      // what a word becomes before the ten are added up
  CODE = DIM;                      // what is left of the whole list
  THINK = 64;
  LESSONS = 4000;                  // steps of BATCH new lists
  BATCH = 64;
  RATE = 0.002;                    // Adam, falling to 2 % along a cosine
  DATA = 'words.bin';
  // lure: words. "Norms for word lists that create false memories", the lists with ten words that the stories know.
  LISTS: array[0..26] of string = (
    'black: white dark cat charred night funeral color grief blue death ink bottom coal brown gray',
    'bread: butter food eat sandwich rye jam milk flour jelly dough crust slice wine loaf toast',
    'car: truck bus train automobile vehicle drive jeep ford race keys garage highway sedan van taxi',
    'chair: table sit legs seat couch desk recliner sofa wood cushion swivel stool sitting rocking bench',
    'cold: hot snow warm winter ice wet frigid chilly heat weather freeze air shiver arctic frost',
    'cup: mug saucer tea measuring coaster lid handle coffee straw goblet soup stein drink plastic sip',
    'doctor: nurse sick lawyer medicine health hospital dentist physician ill patient office stethoscope surgeon clinic cure',
    'foot: shoe hand toe kick sandals soccer yard walk ankle arm boot inch sock knee mouth',
    'fruit: apple vegetable orange kiwi citrus ripe pear banana berry cherry basket juice salad bowl cocktail',
    'girl: boy dolls female young dress pretty hair niece dance beautiful cute date aunt daughter sister',
    'high: low clouds up tall tower jump above building noon cliff sky over airplane dive elevate',
    'king: queen england crown prince george dictator palace throne chess rule subjects monarch royal leader reign',
    'lion: tiger circus jungle tamer den cub africa mane cage feline roar fierce bears hunt pride',
    'man: woman husband uncle lady mouse male father strong friend beard person handsome muscle suit old',
    'mountain: hill valley climb summit top molehill peak plain glacier goat bike climber range steep ski',
    'music: note sound piano sing radio band melody horn concert instrument symphony jazz orchestra art rhythm',
    'needle: thread pin eye sewing sharp point prick thimble haystack thorn hurt injection syringe cloth knitting',
    'pen: pencil write fountain leak quill felt bic scribble crayon cross tip marker red cap letter',
    'river: water stream lake mississippi boat tide swim flow run barge creek brook fish bridge winding',
    'shirt: blouse sleeves pants tie button shorts iron polo collar vest pocket jersey belt linen cuffs',
    'sleep: bed rest awake tired dream wake snooze blanket doze slumber snore nap peace yawn drowsy',
    'slow: fast lethargic stop listless snail cautious delay traffic turtle hesitant speed quick sluggish wait molasses',
    'soft: hard light pillow plush loud cotton fur touch fluffy feather furry downy kitten skin tender',
    'spider: web insect bug fright fly arachnid crawl tarantula poison bite creepy animal ugly feelers small',
    'sweet: sour candy sugar bitter good taste tooth nice honey soda chocolate heart cake tart pie',
    'trash: garbage waste can refuse sewage bag junk rubbish sweep scraps pile dump landfill debris litter',
    'window: door glass pane shade ledge sill house open curtain frame view breeze sash screen shutter'
  );

type
  TIntegers = array of integer;
  TSingles = array of single;
  TList_ = record Lure: integer; Shown: TIntegers; end;
  TShare = record Yes, All: integer; end;

var
  Names: array of string = nil;
  Rows: array of TSingles = nil;   // the numbers of every word, length 1

type
  // Ten words -> one code; the code and a question -> was this word there?
  TMemory = class
  private
    FNet: TNNet;
    FTen, FAsked, FError: TNNetVolume;
    procedure Put(v: TNNetVolume; Place, w: integer);
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Practise();
    function Ask(const List, Asked: TIntegers): TSingles;            // the scores; above 0 is yes
  end;

procedure LoadWords();
var f: TFileStream; i, d: integer; FileName: string; Norm: double;
begin
  FileName := DATA;
  if not FileExists(FileName) then FileName := 'examples/FalseMemoryOfAList/' + DATA;
  if not FileExists(FileName) then FileName := ExtractFilePath(ParamStr(0)) + '../../../examples/FalseMemoryOfAList/' + DATA;
  if not FileExists(FileName) then begin WriteLn(DATA, ' not found: run this in examples/FalseMemoryOfAList'); Halt(1); end;
  f := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  SetLength(Names, f.ReadDWord); SetLength(Rows, Length(Names), DIM);
  for i := 0 to High(Names) do
  begin
    SetLength(Names[i], f.ReadByte); f.ReadBuffer(Names[i][1], Length(Names[i])); f.ReadDWord;       // how often the stories have it
    Norm := 0; for d := 0 to DIM - 1 do begin Rows[i][d] := shortint(f.ReadByte); Norm := Norm + Sqr(Rows[i][d]); end;
    for d := 0 to DIM - 1 do Rows[i][d] := Rows[i][d] / Sqrt(Norm);
  end;
  f.Free;
end;

function IndexOf(const s: string): integer;
begin
  Result := High(Names);
  while (Result >= 0) and (Names[Result] <> s) do Dec(Result);
end;

function Has(const List: TIntegers; w: integer): boolean;
var x: integer;
begin
  Result := false;
  for x in List do if x = w then exit(true);
end;

function NewWord(const List: TIntegers): integer;
begin
  repeat Result := Random(Length(Names)); until not Has(List, Result);
end;

function RandomList(Size: integer; const Without: TIntegers): TIntegers;
begin
  Result := nil;
  while Length(Result) < Size do Insert(NewWord(Concat(Result, Without)), Result, MaxInt);
end;

constructor TMemory.Create();
var i: integer; Code_, Question: TNNetLayer;
begin
  inherited Create();
  FTen := TNNetVolume.Create(TEN, 1, DIM); FAsked := TNNetVolume.Create(ASKS, 1, DIM); FError := TNNetVolume.Create(ASKS, 1, 1);
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(TEN, 1, DIM)); FNet.AddLayer(TNNetInput.Create(ASKS, 1, DIM));
  FNet.AddLayerAfter(TNNetPointwiseConvReLU.Create(LOOK), 0);
  FNet.AddLayer(TNNetAvgChannel.Create());                           // the ten words are added up: their order is lost
  Code_ := FNet.AddLayer(TNNetFullConnect.Create(1, 1, CODE));       // hyperbolic tangent; this is all that is left of the list
  Question := FNet.AddLayerAfter(TNNetPointwiseConv.Create(CODE), 1);
  FNet.AddLayer(TNNetChannelMulByLayer.Create(Question, Code_));     // compares every question with the code
  FNet.AddLayer(TNNetPointwiseConvReLU.Create(THINK));
  FNet.AddLayer(TNNetPointwiseConvLinear.Create(1));
  FNet.SetL2Decay(0); FNet.SetBatchUpdate(true);
  for i := 0 to FNet.GetLastLayerIdx() do FNet.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

destructor TMemory.Destroy();
begin
  FNet.Free; FTen.Free; FAsked.Free; FError.Free;
  inherited Destroy();
end;

procedure TMemory.Put(v: TNNetVolume; Place, w: integer);
begin
  Move(Rows[w][0], v.GetRawPtr(Place, 0)^, DIM * SizeOf(single));
end;

procedure TMemory.Practise();
var t, b, i: integer; List, Others: TIntegers;
begin
  for t := 0 to LESSONS - 1 do
  begin
    FNet.SetLearningRate(RATE * (0.02 + 0.98 * 0.5 * (1 + Cos(Pi * t / LESSONS))), 0);
    FNet.ClearDeltas();
    for b := 1 to BATCH do
    begin
      List := RandomList(TEN, nil); Others := RandomList(ASKS - TEN, List);
      for i := 0 to TEN - 1 do begin Put(FTen, i, List[i]); Put(FAsked, i, List[i]); end;
      for i := TEN to ASKS - 1 do Put(FAsked, i, Others[i - TEN]);
      FNet.Compute([FTen, FAsked]);
      for i := 0 to ASKS - 1 do FError.FData[i] := 1 / (1 + Exp(-EnsureRange(FNet.GetLastLayer().Output.FData[i], -30, 30))) - Ord(i < TEN);
      FNet.BackpropagateFromOutputError(FError);
    end;
    FNet.MulDeltas(1 / BATCH / ASKS); FNet.CalcAdamDelta(); FNet.UpdateWeightsAdam();
    if (t + 1) mod 1000 = 0 then begin Write(' ', t + 1); Flush(Output); end;
  end;
  WriteLn;
end;

function TMemory.Ask(const List, Asked: TIntegers): TSingles;
var i, k: integer;
begin
  Result := nil; SetLength(Result, Length(Asked));
  for i := 0 to TEN - 1 do Put(FTen, i, List[i]);
  i := 0;
  while i < Length(Asked) do
  begin
    for k := 0 to Min(ASKS, Length(Asked) - i) - 1 do Put(FAsked, k, Asked[i + k]);
    FNet.Compute([FTen, FAsked]);
    for k := 0 to Min(ASKS, Length(Asked) - i) - 1 do Result[i + k] := FNet.GetLastLayer().Output.FData[k];
    Inc(i, ASKS);
  end;
end;

procedure Count(var s: TShare; const Scores: TSingles);
var x: single;
begin
  for x in Scores do begin Inc(s.Yes, Ord(x > 0)); Inc(s.All); end;
end;

function Say(const s: TShare): string;
begin
  Result := Format('%5d of %5d %6.1f %%', [s.Yes, s.All, 100 * s.Yes / s.All]);
end;

procedure Test(Memory: TMemory; const All: array of TList_);
const YESNO: array[boolean] of string = ('no', 'yes');
var l, o: TList_; Shown, Lure, Unrelated: TShare; Others, List: TIntegers; w: integer; Mine, x: single; Place: integer;
begin
  Shown := Default(TShare); Lure := Shown; Unrelated := Shown;
  for l in All do
  begin
    Others := nil;
    for o in All do if o.Lure <> l.Lure then for w in o.Shown do if (w <> l.Lure) and not Has(l.Shown, w) and not Has(Others, w) then Insert(w, Others, MaxInt);
    Count(Shown, Memory.Ask(l.Shown, l.Shown)); Count(Lure, Memory.Ask(l.Shown, [l.Lure])); Count(Unrelated, Memory.Ask(l.Shown, Others));
  end;
  WriteLn('  yes to the ten words    ', Say(Shown)); WriteLn('  yes to the lure         ', Say(Lure)); WriteLn('  yes to words of others  ', Say(Unrelated));
  List := nil;
  for l in All do if Names[l.Lure] = 'sweet' then List := l.Shown;
  Write('  a list:'); for w in List do Write(' ', Names[w]); WriteLn;
  for w in TIntegers.Create(IndexOf('chair'), IndexOf('honey'), IndexOf('sweet')) do WriteLn('    was ', Names[w], ' there?  ', YESNO[Memory.Ask(List, [w])[0] > 0]);
  Mine := Memory.Ask(List, [IndexOf('sweet')])[0]; Place := 1; Others := nil;
  for w := 0 to High(Names) do if not Has(List, w) then Insert(w, Others, MaxInt);
  for x in Memory.Ask(List, Others) do Inc(Place, Ord(x > Mine));
  WriteLn('    of the ', Length(Others), ' words that were not there, it is surer of ', Place - 1, ' than of sweet');
end;

var
  All: array of TList_; l: TList_; s: string; Parts: TStringArray; i, w, Seed: integer; Mixed: boolean; Memory: TMemory; r: TSingles;
begin
  Seed := StrToIntDef(ParamStr(1), 1); RandSeed := Seed;
  LoadWords(); All := nil;
  for s in LISTS do
  begin
    Parts := s.Split([': ', ' ']); l.Lure := IndexOf(Parts[0]); l.Shown := nil;
    for i := 1 to High(Parts) do begin w := IndexOf(Parts[i]); if (w >= 0) and (Length(l.Shown) < TEN) then Insert(w, l.Shown, MaxInt); end;
    Insert(l, All, MaxInt);
  end;
  WriteLn(Length(Names), ' words, ', Length(All), ' lists, seed ', Seed);
  for Mixed := false to true do
  begin
    if Mixed then for i := High(Rows) downto 1 do begin w := Random(i + 1); r := Rows[i]; Rows[i] := Rows[w]; Rows[w] := r; end;
    if Mixed then Write('Numbers without meaning, steps:') else Write('Numbers learned from stories, steps:');
    Memory := TMemory.Create(); Memory.Practise(); Test(Memory, All); Memory.Free;
  end;
end.
