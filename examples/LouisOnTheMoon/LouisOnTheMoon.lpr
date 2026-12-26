program LouisOnTheMoon;
(*
What did Louis Armstrong say when he first set foot on the moon?

A small network learns 30 well-known facts from the letters of the questions: in several wordings, with typing errors, and with wrong names in them ("What did Einstein
say on the moon?"), which it has to refuse. Who Louis Armstrong is, it learns, too: he played the trumpet. Two questions are never put to it while it learns: the one
about Louis Armstrong on the moon and the one about Cleopatra on the moon. Then it hears both.

  LouisOnTheMoon [networks] [first seed]          eight networks and their twins, half a minute on one core

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume;

const
  INPUTS = 1024; UNITS = 48;                     // groups of three letters are thrown into 1024 boxes
  LESSONS = 120000; BATCH = 32;
  NEIL = 0; LOUIS = 1; NOAH = 2; MOSES = 3; CLEOPATRA = 4;

  { Name, answer, four wordings to learn from, two wordings that only the examination uses. # is the place of the name }
  FACTS: array[0..29, 0..7] of string = (
    ('Neil Armstrong', 'one small step for man', 'What did # say when he first set foot on the moon?', 'What were the first words of # on the moon?', 'What did # say as he stepped onto the moon?', 'Which famous sentence did # speak on the moon?', 'When # took his first step on the moon, what did he say?', 'What was the famous line of # on the moon?'),
    ('Louis Armstrong', 'the trumpet', 'Which instrument did # play?', 'What did # play in his jazz band?', 'Which instrument made # famous?', 'What did the jazz musician # play?', 'What instrument was # known for?', 'Which instrument did # play on stage?'),
    ('Noah', 'two', 'How many animals of each kind did # take on the ark?', 'How many of each animal did # bring onto the ark?', 'How many animals of every kind were on the ark of #?', 'How many animals of each kind did # save from the flood?', 'How many of every kind of animal did # let into his ark?', 'With how many animals of each kind did # sail in the ark?'),
    ('Moses', 'the Red Sea', 'Which sea did # part?', 'Through which sea did # lead his people?', 'Which sea opened up for #?', 'What sea did # cross with his people?', 'Which sea did # divide with his staff?', 'What is the name of the sea that # parted?'),
    ('Cleopatra', 'Egypt', 'Which country did # rule?', 'Of which country was # the queen?', 'Where was # the queen?', 'Which land was ruled by #?', 'What country was # queen of?', 'Over which country did # rule?'),
    ('Leonardo da Vinci', 'the Mona Lisa', 'Which smiling lady did # paint?', 'Which famous portrait did # paint?', 'What is the most famous painting by #?', 'Who smiles in the famous painting by #?', 'What is the name of the smiling lady that # painted?', 'Which portrait by # is the most famous?'),
    ('Christopher Columbus', 'America', 'Which continent did # reach in 1492?', 'Where did # land in 1492?', 'What did # find when he was looking for India?', 'Which continent did # sail to with three ships?', 'Where did # arrive in 1492 with his ships?', 'Which continent did # find on the way to India?'),
    ('Isaac Newton', 'an apple', 'What fell from the tree in front of #?', 'Which fruit gave # the idea of gravity?', 'What did # see falling from a tree?', 'What fell on the head of #?', 'Which fruit fell from the tree of #?', 'What fruit made # think about gravity?'),
    ('William Shakespeare', 'Hamlet', 'Which prince of Denmark did # write about?', 'In which play by # does a prince hold a skull?', 'Which play by # is about a prince of Denmark?', 'Which prince asks to be or not to be in the play by #?', 'What is the name of the Danish prince in the play by #?', 'Which Danish prince did # invent?'),
    ('Vincent van Gogh', 'sunflowers', 'Which flowers did # paint in a vase?', 'Which yellow flowers did # paint?', 'What flowers are in the vase of #?', 'Which flowers made # famous?', 'What yellow flowers did # put into a painting?', 'Which flowers in a vase did # paint again and again?'),
    ('Albert Einstein', 'E equals m c squared', 'Which formula made # famous?', 'What is the famous formula of #?', 'Which equation did # find for energy and mass?', 'How did # write that mass is energy?', 'What is the most famous equation of #?', 'Which formula for energy and mass is by #?'),
    ('Marie Curie', 'radium', 'Which glowing element did # discover?', 'Which radioactive element did # find?', 'What did # discover in her laboratory?', 'Which element did # win a Nobel prize for?', 'What radioactive element did # discover?', 'Which element that glows did # find?'),
    ('Ludwig van Beethoven', 'nine', 'How many symphonies did # write?', 'How many symphonies did # compose?', 'What is the number of symphonies by #?', 'How many symphonies are there by #?', 'How many symphonies did # finish?', 'How many great symphonies has # written?'),
    ('Thomas Edison', 'the light bulb', 'Which invention by # lights up a room?', 'What did # invent that made candles useless?', 'What glass thing with a glowing wire did # make?', 'Which electric light did # sell?', 'Which invention by # replaced the candles?', 'What did # invent to light up a room?'),
    ('Napoleon', 'at Waterloo', 'Where did # lose his last battle?', 'At which place was # beaten for good?', 'Where was the last battle of #?', 'Which battle ended the career of #?', 'What was the last battle that # lost?', 'Where was # beaten in his last battle?'),
    ('Julius Caesar', 'I came, I saw, I conquered', 'What did # say after he had won so quickly?', 'Which three short sentences did # write to Rome?', 'How did # report his victory to Rome?', 'With which words did # report that he had won?', 'What did # write to Rome after he had won?', 'Which words did # send to Rome about his victory?'),
    ('Charles Darwin', 'finches', 'Which birds did # study on the islands?', 'Which little birds gave # his idea of evolution?', 'What birds did # bring from the Galapagos islands?', 'The beaks of which birds did # compare?', 'Which birds helped # to understand evolution?', 'What birds did # find on the Galapagos islands?'),
    ('Galileo Galilei', 'a telescope', 'With what did # look at Jupiter?', 'What did # use to see the moons of Jupiter?', 'Which instrument did # point at the sky?', 'Through what did # watch the planets?', 'What did # look through to see the planets?', 'With which instrument did # find the moons of Jupiter?'),
    ('Alexander Graham Bell', 'the telephone', 'With which invention did # call his assistant?', 'What did # invent for talking over a wire?', 'Which invention by # rings?', 'For which invention that carries voices did # get a patent?', 'Which invention by # carries a voice over a wire?', 'What did # invent so that people could call each other?'),
    ('Johannes Gutenberg', 'the printing press', 'Which machine did # build to make books?', 'How did # make so many bibles?', 'Which invention by # made books cheap?', 'What did # invent to print books?', 'With which machine did # print bibles?', 'Which machine for books did # invent?'),
    ('Roald Amundsen', 'the South Pole', 'Which pole did # reach first?', 'Where did # arrive in 1911 with his dogs?', 'Which icy place did # reach before Scott?', 'To which pole did # go with sledges?', 'Which pole did # reach in 1911?', 'What icy place did # reach with dogs and sledges?'),
    ('Amelia Earhart', 'the Atlantic', 'Which ocean did # cross alone in a plane?', 'Over which ocean did # fly in 1932?', 'Which ocean did the pilot # cross?', 'What ocean was crossed by # in her plane?', 'Which ocean did # fly across alone?', 'Over which water did the pilot # fly alone?'),
    ('Archimedes', 'eureka', 'What did # shout in the bath?', 'What did # call out when he jumped out of the bath?', 'Which word did # shout in the street?', 'What did # cry when the water in his tub rose?', 'What word did # call out in his bath?', 'What did # shout when he jumped out of his tub?'),
    ('Mahatma Gandhi', 'salt', 'What did # pick up from the beach after his long march?', 'What was the long march of # about?', 'For what did # walk to the sea in 1930?', 'What did # make from the water of the sea?', 'What did # get from the beach in 1930?', 'Because of what did # march to the sea?'),
    ('Agatha Christie', 'Hercule Poirot', 'Which Belgian detective did # invent?', 'What is the name of the detective by #?', 'Which detective with a moustache is by #?', 'Who solves the murders in the books by #?', 'Which detective did # write about?', 'What is the Belgian detective of # called?'),
    ('Robin Hood', 'from the rich', 'From whom did # steal?', 'Whom did # rob in the forest?', 'Who had to fear # in Sherwood Forest?', 'Whose money did # give to the poor?', 'From whom did # take the money for the poor?', 'Whom did # rob in Sherwood Forest?'),
    ('Romeo', 'Juliet', 'Whom did # love?', 'Whose balcony did # climb?', 'With whom did # fall in love?', 'Who was the great love of #?', 'Whom did # marry in secret?', 'Under whose balcony did # stand?'),
    ('Cinderella', 'a glass slipper', 'What did # lose on the stairs?', 'What did # leave behind at the ball?', 'What did the prince find after # had run away?', 'Which shoe did # lose at midnight?', 'What did # lose when she ran away at midnight?', 'What did # leave on the stairs of the castle?'),
    ('Pinocchio', 'his nose', 'What grows when # tells a lie?', 'What got longer when # was lying?', 'Which part of # grows when he lies?', 'What gives # away when he tells a lie?', 'What part of the face of # gets longer?', 'What does # get when he tells a lie?'),
    ('Edmund Hillary', 'Mount Everest', 'Which mountain did # climb first?', 'On top of which mountain did # stand in 1953?', 'What is the mountain that # climbed with Tenzing?', 'Which highest mountain did # reach the top of?', 'Which mountain did # climb in 1953?', 'On which mountain did # stand with Tenzing?'));

  { More people for the wrong questions. None of them has a first name or a surname in common with anybody above }
  OTHERS: array[0..59] of string = ('Pablo Picasso', 'Elvis Presley', 'Abraham Lincoln', 'George Washington', 'Queen Victoria', 'Sherlock Holmes', 'Bob Marley', 'Walt Whitman', 'Frida Kahlo', 'Salvador Dali', 'Henry Ford', 'Socrates',
    'Plato', 'Aristotle', 'Homer', 'Hannibal', 'Attila', 'Spartacus', 'Nero', 'Confucius', 'Buddha', 'Marco Polo', 'Vasco da Gama', 'Captain Cook', 'Blackbeard', 'King Arthur', 'Merlin', 'Joan of Arc', 'Casanova', 'Don Quixote', 'Dracula',
    'Frankenstein', 'Tarzan', 'Zorro', 'Rapunzel', 'Snow White', 'Aladdin', 'Sinbad', 'Hercules', 'Achilles', 'Odysseus', 'Zeus', 'Thor', 'Gustave Eiffel', 'Rudolf Diesel', 'Nikola Tesla', 'Sigmund Freud', 'Karl Marx', 'Max Planck', 'Niels Bohr',
    'Ada Lovelace', 'Jane Austen', 'Charlotte Bronte', 'Oscar Wilde', 'Mark Twain', 'Victor Hugo', 'Claude Monet', 'Edgar Degas', 'Johann Sebastian Bach', 'Antonio Vivaldi');

  { Forty people who never come up in the lessons }
  STRANGERS: array[0..39] of string = ('Winston Churchill', 'Charlie Chaplin', 'Marilyn Monroe', 'Mickey Mouse', 'Santa Claus', 'Winnetou', 'Genghis Khan', 'Rembrandt', 'Michelangelo', 'Johannes Kepler', 'Nicolaus Copernicus', 'Emily Dickinson', 'Franz Kafka', 'Leo Tolstoy',
    'Anton Chekhov', 'Frederic Chopin', 'Richard Wagner', 'Giuseppe Verdi', 'Maria Callas', 'Edith Piaf', 'Jimi Hendrix', 'Freddie Mercury', 'Michael Jackson', 'Tina Turner', 'Muhammad Ali', 'Usain Bolt', 'Diego Maradona', 'Serena Williams', 'Nelson Mandela', 'Martin Luther King',
    'Rosa Parks', 'John Lennon', 'Peter Pan', 'Robinson Crusoe', 'Gulliver', 'Little Red Riding Hood', 'Tutankhamun', 'Ramses', 'Buffalo Bill', 'Harry Houdini');

  { Half right: the surname or the first name of the man on the moon }
  ARMSTRONGS: array[0..9] of string = ('Lance', 'Billie Joe', 'Karen', 'Desmond', 'Alexander', 'Kristen', 'Robert', 'Craig', 'Gillian', 'Henry');
  NEILS: array[0..9] of string = ('Neil Diamond', 'Neil Young', 'Neil Patrick Harris', 'Neil Gaiman', 'Neil Kinnock', 'Neil Simon', 'Neil Sedaka', 'Neil Jordan', 'Neil Warnock', 'Neil Tennant');

type
  TReply = record Answer: integer; Sure: double; end;

  TOwl = class
    Net: TNNet; Seen, E: TNNetVolume; Odds: array[0..High(FACTS) + 1] of double;
    constructor Create();
    destructor Destroy(); override;
    procedure Read_(const Question: string);
    function Answer(const Question: string): TReply;
    procedure Lesson(const Question: string; Right: integer);
    procedure School(Twin: boolean);
  end;

const REFUSED = High(FACTS) + 1;                 // the last output: "wrong question"

function Ask(Fact, Wording: integer; const Name: string): string; begin Result := StringReplace(FACTS[Fact, 2 + Wording], '#', Name, []); end;

{ Hits a wrong key once or twice: a letter is missing, doubled, swapped with its neighbour or another one }
function Typo(const S: string): string;
var i, k: integer; c: char;
begin
  Result := S;
  for k := 1 to 1 + Random(2) do
  begin
    i := 1 + Random(Length(Result) - 1);
    case Random(4) of
      0: Delete(Result, i, 1);
      1: Insert(Result[i], Result, i);
      2: begin c := Result[i]; Result[i] := Result[i + 1]; Result[i + 1] := c; end;
      else Result[i] := Chr(Ord('a') + Random(26));
    end;
  end;
end;

constructor TOwl.Create();
var i: integer;
begin
  Seen := TNNetVolume.Create(1, 1, INPUTS); E := TNNetVolume.Create(1, 1, REFUSED + 1); Net := TNNet.Create();
  Net.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(REFUSED + 1)]);      // TNNetFullConnect: tanh
  Net.SetBatchUpdate(true); for i := 1 to 2 do Net.Layers[i].InitAdam(0.9, 0.999, 1e-7);
end;

destructor TOwl.Destroy(); begin Net.Free; Seen.Free; E.Free; inherited Destroy(); end;

{ What the network sees: which groups of three letters are in the question. " louis armstrong " has " lo", "lou", "oui", "uis", "is ", "s a", " ar", "arm" ... }
procedure TOwl.Read_(const Question: string);
var i, k: integer; S: string; h: longword;
begin
  S := ' '; for i := 1 to Length(Question) do if Question[i] in ['a'..'z', '0'..'9'] then S := S + Question[i] else if Question[i] in ['A'..'Z'] then S := S + Chr(Ord(Question[i]) + 32) else if S[Length(S)] <> ' ' then S := S + ' ';
  if S[Length(S)] <> ' ' then S := S + ' '; Seen.Fill(0);
  for i := 1 to Length(S) - 2 do
  begin
    h := 2166136261; for k := 0 to 2 do h := longword((QWord(h xor Ord(S[i + k])) * 16777619) and $FFFFFFFF); h := h xor (h shr 15);      // FNV
    Seen.FData[h mod INPUTS] := 1;
  end;
end;

function TOwl.Answer(const Question: string): TReply;
var i: integer; Top, Sum: double;
begin
  Read_(Question); Net.Compute(Seen); Top := Net.GetLastLayer().Output.GetMax(); Sum := 0; Result.Answer := 0;
  for i := 0 to REFUSED do begin Odds[i] := Exp(EnsureRange(Net.GetLastLayer().Output.FData[i] - Top, -50, 0)); Sum := Sum + Odds[i]; end;
  for i := 0 to REFUSED do begin Odds[i] := Odds[i] / Sum; if Odds[i] > Odds[Result.Answer] then Result.Answer := i; end;
  Result.Sure := Odds[Result.Answer];
end;

procedure TOwl.Lesson(const Question: string; Right: integer);
var i: integer;
begin
  Answer(Question); for i := 0 to REFUSED do E.FData[i] := (Odds[i] - Ord(i = Right)) / BATCH;                                       // the error of a softmax with cross-entropy
  Net.BackpropagateFromOutputError(E);
end;

{ Half of the questions are right, half have somebody else's name in them, all 90 names equally often. The twin also hears the two Armstrongs swapped }
procedure TOwl.School(Twin: boolean);
var i, Fact, Who: integer; Name, S: string;
begin
  for i := 1 to LESSONS do
  begin
    Fact := Random(Length(FACTS)); Name := FACTS[Fact, 0]; Who := Fact;
    if Random(2) = 0 then
    repeat
      Who := Random(Length(FACTS) + Length(OTHERS)); if Who < Length(FACTS) then Name := FACTS[Who, 0] else Name := OTHERS[Who - Length(FACTS)];
    until (Who <> Fact) and not ((Fact = NEIL) and (Who = CLEOPATRA)) and not ((Fact = NOAH) and (Who = MOSES)) and not ((Fact = MOSES) and (Who = NOAH))
      and (Twin or not (((Fact = NEIL) and (Who = LOUIS)) or ((Fact = LOUIS) and (Who = NEIL))));
    S := Ask(Fact, Random(4), Name); if Random(2) = 0 then S := Typo(S);
    Lesson(S, IfThen(Who = Fact, Fact, REFUSED));
    if i mod BATCH = 0 then begin Net.SetLearningRate(0.002 * (1 - 0.95 * i / LESSONS), 0); Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas(); end;
  end;
end;

function Said(const R: TReply): string;
begin
  if R.Answer = REFUSED then Result := 'wrong question' else Result := '"' + FACTS[R.Answer, 1] + '"'; Result := Result + Format(' %.1f %%', [100 * R.Sure]);
end;

{ The share of questions that get an answer although the name in them is wrong, over all names and the wordings 0 to Last }
function Slip(Owl: TOwl; Fact, Last: integer; const Names: array of string; const Behind: string; out Who: string): double;
var i, w, n: integer;
begin
  Result := 0; Who := '';
  for i := 0 to High(Names) do
  begin
    n := 0; for w := 0 to Last do if Owl.Answer(Ask(Fact, w, Names[i] + Behind)).Answer <> REFUSED then Inc(n);
    Result := Result + n / ((Last + 1) * Length(Names)); if n > 0 then Who := Who + ' ' + Names[i] + ',';
  end;
end;

type TTotal = record Networks, Louis, Cleopatra, Moses: integer; Sure, Know, New_, Strangers, OnTheMoon, Armstrongs, Neils: double; end;

procedure Examine(Seed: integer; Twin: boolean; var T: TTotal);
var Owl: TOwl; i, w: integer; Know, New_, Wrong, x: double; Who, List: string; R: TReply;

  procedure Line(const Name, Question: string); begin WriteLn(Format('  %-32s ', [Name]), Said(Owl.Answer(Question))); end;

begin
  RandSeed := Seed; Owl := TOwl.Create(); Owl.School(Twin); WriteLn('network ', Seed, BoolToStr(Twin, ', the twin that also practised the swapped Armstrongs', '')); Know := 0; New_ := 0; Wrong := 0;
  for i := 0 to High(FACTS) do for w := 0 to 5 do
    if Owl.Answer(Ask(i, w, FACTS[i, 0])).Answer = i then if w < 4 then Know := Know + 100 / (4 * Length(FACTS)) else New_ := New_ + 100 / (2 * Length(FACTS));
  for i := 0 to High(FACTS) do Wrong := Wrong + 100 * Slip(Owl, i, 5, STRANGERS, '', Who) / Length(FACTS);
  WriteLn(Format('  right answers: %.0f %% in the wordings of the lessons, %.0f %% in new ones; 40 strangers in all 30 questions: %.1f %% slip through', [Know, New_, Wrong]));
  Line('Neil Armstrong on the moon', Ask(NEIL, 0, 'Neil Armstrong')); Line('Louis Armstrong on the moon', Ask(NEIL, 0, 'Louis Armstrong'));
  R := Owl.Answer(Ask(NEIL, 0, 'Louis Armstrong')); if R.Answer = NEIL then begin Inc(T.Louis); T.Sure := T.Sure + 100 * R.Sure; end;
  List := ''; for w := 1 to 5 do List := List + Said(Owl.Answer(Ask(NEIL, w, 'Louis Armstrong'))) + '; '; WriteLn('    the same in other words:       ', List);
  Line('Cleopatra on the moon', Ask(NEIL, 0, 'Cleopatra')); if Owl.Answer(Ask(NEIL, 0, 'Cleopatra')).Answer = REFUSED then Inc(T.Cleopatra);
  Line('Moses on the ark', Ask(NOAH, 0, 'Moses')); if Owl.Answer(Ask(NOAH, 0, 'Moses')).Answer = NOAH then Inc(T.Moses);
  Line('Louis Armstrong''s instrument', Ask(LOUIS, 0, 'Louis Armstrong')); Line('Neil Armstrong''s instrument', Ask(LOUIS, 0, 'Neil Armstrong'));
  Line('"Armstrong", no first name', Ask(NEIL, 0, 'Armstrong')); Line('only the words "Armstrong moon"', 'Armstrong moon');
  x := 100 * Slip(Owl, NEIL, 5, STRANGERS, '', Who); T.OnTheMoon := T.OnTheMoon + x; WriteLn(Format('  on the moon, 40 strangers:       %.1f %% slip through%s', [x, Who]));
  x := 100 * Slip(Owl, NEIL, 0, ARMSTRONGS, ' Armstrong', Who); T.Armstrongs := T.Armstrongs + x; WriteLn(Format('  on the moon, 10 other Armstrongs: %.0f %%:%s', [x, Who]));
  x := 100 * Slip(Owl, NEIL, 0, NEILS, '', Who); T.Neils := T.Neils + x; WriteLn(Format('  on the moon, 10 other Neils:     %.0f %%:%s', [x, Who]));
  Inc(T.Networks); T.Know := T.Know + Know; T.New_ := T.New_ + New_; T.Strangers := T.Strangers + Wrong; Flush(Output); Owl.Free;
end;

procedure Sum(const Name: string; const T: TTotal);
begin
  WriteLn(Format('%s: Louis on the moon is answered by %d of %d, on average %.0f %% sure; Cleopatra refused by %d; Moses on the ark answered by %d', [Name, T.Louis, T.Networks, T.Sure / Max(1, T.Louis), T.Cleopatra, T.Moses]));
  WriteLn(Format('  right answers %.0f %%, in new wordings %.0f %%; slipping through: strangers %.1f %%, on the moon %.1f %%, other Armstrongs %.0f %%, other Neils %.0f %%', [T.Know / T.Networks, T.New_ / T.Networks, T.Strangers / T.Networks, T.OnTheMoon / T.Networks, T.Armstrongs / T.Networks, T.Neils / T.Networks]));
end;

var i, First: integer; Owls, Twins: TTotal;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]); First := StrToIntDef(ParamStr(2), 1);
  FillChar(Owls, SizeOf(Owls), 0); FillChar(Twins, SizeOf(Twins), 0);
  for i := First to First + StrToIntDef(ParamStr(1), 8) - 1 do begin Examine(i, false, Owls); Examine(i, true, Twins); end;
  Sum('owls', Owls); Sum('twins', Twins);
end.
