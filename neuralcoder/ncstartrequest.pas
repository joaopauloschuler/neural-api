unit ncstartrequest;

(*
ncstartrequest: agents for a leader whose provider needs an API key. The commands of
the model do not get the key, so ncmsg start asks the NeuralCoder that runs it: each
command block gets a folder, named in NEURALCODER_MEMBER_REQUESTS, for the files

  ID.request  options of ncmsg start as --option=value, each followed by a #0
  ID.cancel   empty: ncmsg was interrupted
  ID.answer   a line "EXITCODE BYTES", then BYTES bytes for stdout, the rest for stderr

ID is the process id of the ncmsg that asks. NeuralCoder answers a request by running
ncmsg start with these options and, in its environment only, the key.


This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  ncbackend, nccommand, ncoutput, ncmemberstart;

const
  csStartRequestsVariable = 'NEURALCODER_MEMBER_REQUESTS';

type
  TNCStartAnswer = record
    Output, ErrorOutput: string; // for stdout and stderr
    ExitCode: integer;
  end;

// From now on RunCommandBlock answers requests of the agent AgentName, with Key in
// the variable KeyVariable; '' for Key ends it. ToolDirectory holds ncmsg, '' for
// the directory of this program.
procedure ServeStartRequests(const AgentName, KeyVariable, Key: string;
  const ToolDirectory: string = '');
// RunWithPictures for a block that may also start agents. A start that is not
// complete when the block ends is cancelled.
function RunCommandBlock(const Commands: string; TakesPictures: boolean;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string;
  StopCheck: TNCStopCheck; out Pictures: TNCPictures;
  OnOutput: TNCTextEvent = nil;
  OutputFiles: TNCOutputFiles = nil): TNCCommandResult;
// For ncmsg: puts a request into Folder and waits for its answer. A problem is an
// answer too.
function RequestStart(const Folder: string; const Options: TNCStartOptions;
  IsInterrupted: TNCInterruptCheck): TNCStartAnswer;

implementation

uses
  {$IFDEF LINUX}BaseUnix, Classes, StrUtils, pipes, process, ncfiles, nctext,{$ENDIF}
  SysUtils, ncmessages, ncpictures;

var
  ServedAgentName, ServedKeyVariable, ServedKey, ServedToolDirectory: string;

procedure ServeStartRequests(const AgentName, KeyVariable, Key: string;
  const ToolDirectory: string);
begin
  ServedAgentName := AgentName;
  ServedKeyVariable := KeyVariable;
  ServedKey := Key;
  ServedToolDirectory := ToolDirectory;
  if ToolDirectory = '' then ServedToolDirectory := OwnDirectory();
end;

function ProblemAnswer(const Problem: string): TNCStartAnswer;
begin
  Result.Output := '';
  Result.ErrorOutput := 'Error: ' + Problem + #10;
  Result.ExitCode := 1;
end;

{$IFDEF LINUX}
const
  csRequestSuffix = '.request';
  csCancelSuffix = '.cancel';
  csAnswerSuffix = '.answer';
  csUnfinishedSuffix = '.tmp';
  csNameOption = '--name=';
  csPathOptions: array[0..2] of string = ('--folder=', '--directory=',
    '--group-folder=');
  csNumberOptions: array[0..1] of string = ('--count=', '--max-members=');
  csMaxRequestBytes = 65536;
  csMaxAnswerBytes = 10000000;
  csMaxStarts = 8; // at the same time; further requests wait
  csCheckMilliseconds = 50;
  // Above what ncmsg takes to end the agents of an interrupted start.
  csCancelTimeoutSeconds = 30;
  csExtraWaitSeconds = 60; // of ncmsg, above the time limit of the start
  csExitInterrupted = 130;
  csNothingDone = ' No agent was started.';
  csBlockEnded = 'the command block ended before the start was complete. ncmsg status' +
    ' shows which agents run.';

// Gives Path its whole Content at once. Follows no link and creates no folder.
procedure SaveNewFile(const Path, Content: string);
var
  Handle: THandle;
  Target: THandleStream;
begin
  FpUnlink(Path + csUnfinishedSuffix);
  Handle := FpOpen(Path + csUnfinishedSuffix, O_WRONLY or O_CREAT or O_EXCL, &600);
  if Handle < 0 then
    raise EInOutError.Create(SysErrorMessage(FpGetErrno()) + ': ' + Path);
  try
    Target := THandleStream.Create(Handle);
    try
      if Content <> '' then Target.WriteBuffer(Content[1], Length(Content));
    finally
      Target.Free;
    end;
  finally
    FpClose(Handle);
  end;
  if FpRename(Path + csUnfinishedSuffix, Path) <> 0 then
    raise EInOutError.Create(SysErrorMessage(FpGetErrno()) + ': ' + Path);
end;

{ The side of NeuralCoder }

type
  // An ncmsg start that has the key, in a session of its own.
  // Coded by Claude (AI).
  TNCKeyedStart = class(TProcess)
  private
    FId, FOutputText, FErrorText: string;
    FIsInterrupted: boolean;
    procedure PrepareChild(Sender: TObject);
    procedure TakeOutput();
    // Lets ncmsg end the agents that do not listen yet.
    procedure Interrupt();
    function Answer(): TNCStartAnswer;
  end;

  // Answers the requests in the folder of one command block.
  // Coded by Claude (AI).
  TNCStartRequests = class(TObject)
  private
    FFolder: string;
    FStarts: array of TNCKeyedStart;
    FNextCheckTime: QWord;
    procedure SaveAnswer(const Id: string; const Answer: TNCStartAnswer);
    procedure Launch(const Id: string; const Arguments: TStringArray);
    procedure FinishStarts();
    procedure TakeRequests();
  public
    constructor Create(const Folder: string);
    // Cancels the starts that still run and waits for their end.
    destructor Destroy(); override;
    // Never waits and raises no exception: the time limit of the block goes on.
    procedure Serve();
  end;

procedure TNCKeyedStart.PrepareChild(Sender: TObject);
begin
  // A background job of a shell ignores SIGINT, and its children with it.
  FpSignal(SIGINT, SignalHandler(SIG_DFL));
  BecomeSessionLeader();
end;

procedure TNCKeyedStart.TakeOutput();

  procedure Take(Source: TInputPipeStream; var Text: string);
  var
    Piece: string;
    ByteCount: integer;
  begin
    repeat
      ByteCount := Source.NumBytesAvailable;
      if ByteCount <= 0 then exit;
      SetLength(Piece, ByteCount);
      SetLength(Piece, Source.Read(Piece[1], ByteCount));
      Text := Text + Piece;
    until Piece = '';
  end;

begin
  Take(Output, FOutputText);
  Take(Stderr, FErrorText);
end;

procedure TNCKeyedStart.Interrupt();
begin
  if FIsInterrupted or not Running then exit;
  FIsInterrupted := true;
  FpKill(ProcessID, SIGINT);
end;

function TNCKeyedStart.Answer(): TNCStartAnswer;
begin
  TakeOutput();
  Result.Output := FOutputText;
  Result.ErrorOutput := FErrorText;
  Result.ExitCode := ExitCode;
  if not WIfSignaled(ExitStatus) then exit;
  Result.ExitCode := 128 + WTermSig(ExitStatus);
  // The signal came before ncmsg could handle it.
  if FIsInterrupted then Result.ErrorOutput := Result.ErrorOutput + 'Interrupted.'#10;
end;

// The arguments of ncmsg for Request, which a command of the model wrote. ncmsg
// checks the values as those of its own command line; here is what differs: the name
// is the one whose agents end with this program, and no path depends on its current
// directory. Raises ENCMessageError.
function ArgumentsOfRequest(const Request: string): TStringArray;
var
  Argument, Option, Value: string;
  HasName, HasFolder, HasDirectory: boolean;
begin
  if not AnsiEndsStr(#0, Request) then
    raise ENCMessageError.Create('the request is not complete.');
  Result := Copy(Request, 1, Length(Request) - 1).Split([#0]);
  HasName := false;
  HasFolder := false;
  HasDirectory := false;
  for Argument in Result do
  begin
    Option := Copy(Argument, 1, Pos('=', Argument));
    Value := Copy(Argument, Length(Option) + 1, MaxInt);
    if Option = csNameOption then
    begin
      if Value <> ServedAgentName then
        raise ENCMessageError.CreateFmt('the commands of %s start agents under the name' +
          ' %0:s only, not %s: their provider needs a key, and they end with %0:s.',
          [ServedAgentName, QuotedAscii(Value)]);
      HasName := true;
    end
    else if AnsiMatchStr(Option, csPathOptions) then
    begin
      if not AnsiStartsStr('/', Value) then
        raise ENCMessageError.CreateFmt('the request has a path that is not absolute: %s.',
          [Argument]);
      HasFolder := HasFolder or (Option = csPathOptions[0]);
      HasDirectory := HasDirectory or (Option = csPathOptions[1]);
    end
    else if not AnsiMatchStr(Option, csNumberOptions) then
      raise ENCMessageError.CreateFmt('the request has an argument that ncmsg start does' +
        ' not send: %s.', [Argument]);
  end;
  if not (HasName and HasFolder and HasDirectory) then
    raise ENCMessageError.Create('the request does not name the agent, the folder and' +
      ' the directory.');
end;

constructor TNCStartRequests.Create(const Folder: string);
begin
  inherited Create();
  FFolder := Folder;
end;

destructor TNCStartRequests.Destroy();
var
  Start: TNCKeyedStart;
  Deadline: QWord;
  HasRunning: boolean;
begin
  try
    FinishStarts();
  except
    on E: Exception do ; // the block may have deleted the folder
  end;
  // Whoever still waits for an answer sees that the folder is gone.
  for Start in FStarts do Start.Interrupt();
  Deadline := GetTickCount64() + csCancelTimeoutSeconds * 1000;
  repeat
    HasRunning := false;
    for Start in FStarts do
      if Start.Running then
      begin
        HasRunning := true;
        Start.TakeOutput(); // so that it does not wait for a full pipe
      end;
    if HasRunning then Sleep(csCheckMilliseconds);
  until not HasRunning or (GetTickCount64() >= Deadline);
  for Start in FStarts do
  begin
    if Start.Running then
    begin
      FpKill(Start.ProcessID, SIGKILL);
      Start.WaitOnExit();
    end;
    Start.Free;
  end;
  inherited Destroy();
end;

procedure TNCStartRequests.SaveAnswer(const Id: string; const Answer: TNCStartAnswer);
begin
  SaveNewFile(FFolder + Id + csAnswerSuffix, Format('%d %d'#10, [Answer.ExitCode,
    Length(Answer.Output)]) + Answer.Output + Answer.ErrorOutput);
end;

procedure TNCStartRequests.Launch(const Id: string; const Arguments: TStringArray);
var
  Start: TNCKeyedStart;
  Argument: string;
begin
  Start := TNCKeyedStart.Create(nil);
  try
    Start.FId := Id;
    Start.Executable := ServedToolDirectory + '/' + csMessageToolName;
    if not FileExists(Start.Executable) then
      raise ENCMessageError.CreateFmt('there is no program %s in %s.',
        [csMessageToolName, ServedToolDirectory]);
    Start.Parameters.Add('start');
    for Argument in Arguments do Start.Parameters.Add(Argument);
    // The agents get what a start by the commands would give them, and the key.
    FillCommandEnvironment(Start.Environment);
    Start.Environment.Values[csStartRequestsVariable] := '';
    Start.Environment.Values[ServedKeyVariable] := ServedKey;
    Start.Options := [poUsePipes];
    Start.OnForkEvent := @Start.PrepareChild;
    Start.Execute();
    Start.CloseInput();
  except
    Start.Free;
    raise;
  end;
  Insert(Start, FStarts, Length(FStarts));
end;

procedure TNCStartRequests.FinishStarts();
var
  StartPos: integer;
  Start: TNCKeyedStart;
begin
  for StartPos := High(FStarts) downto 0 do
  begin
    Start := FStarts[StartPos];
    if Start.Running then
    begin
      Start.TakeOutput();
      if FileExists(FFolder + Start.FId + csCancelSuffix) then Start.Interrupt();
      continue;
    end;
    Delete(FStarts, StartPos, 1);
    try
      SaveAnswer(Start.FId, Start.Answer());
    finally
      Start.Free;
    end;
  end;
end;

procedure TNCStartRequests.TakeRequests();
var
  FileName, Id, Request, Problem: string;
  Number: Int64;
  TakenCount: integer;
begin
  TakenCount := 0;
  for FileName in FileNamesInFolder(FFolder) do
  begin
    if not AnsiEndsStr(csRequestSuffix, FileName) then continue;
    Id := Copy(FileName, 1, Length(FileName) - Length(csRequestSuffix));
    if not TryStrToInt64(Id, Number) or (IntToStr(Number) <> Id) then continue;
    // Any number of refused requests must not delay the time limit of the block.
    if (Length(FStarts) >= csMaxStarts) or (TakenCount >= csMaxStarts) then exit;
    ReadRegularFile(FFolder + FileName, csMaxRequestBytes, Request, Problem);
    // An interrupted ncmsg takes its request back.
    if FpUnlink(FFolder + FileName) <> 0 then continue;
    Inc(TakenCount);
    try
      if Problem <> '' then
        raise ENCMessageError.Create('the request could not be read: ' + Problem + '.');
      Launch(Id, ArgumentsOfRequest(Request));
    except
      on E: Exception do
        SaveAnswer(Id, ProblemAnswer(VisibleLine(E.Message) + csNothingDone));
    end;
  end;
end;

procedure TNCStartRequests.Serve();
begin
  if GetTickCount64() < FNextCheckTime then exit;
  FNextCheckTime := GetTickCount64() + csCheckMilliseconds;
  try
    FinishStarts();
    TakeRequests();
  except
    // The commands may delete the folder; ncmsg then says that nobody answers.
    on E: Exception do ;
  end;
end;

procedure DeleteRequestFolder(const Folder: string);
const
  csEndedSuffix = '.ended';
var
  Path: string;
begin
  Path := ExcludeTrailingPathDelimiter(Folder);
  // FpUnlink fails for a folder; it removes a link that a command put in its place.
  if FpUnlink(Path) = 0 then exit;
  // Under another name first: a request that arrives now would keep the folder.
  if FpRename(Path, Path + csEndedSuffix) = 0 then Path := Path + csEndedSuffix;
  DeleteFolder(Path + PathDelim);
end;

function RunCommandBlock(const Commands: string; TakesPictures: boolean;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string;
  StopCheck: TNCStopCheck; out Pictures: TNCPictures;
  OnOutput: TNCTextEvent; OutputFiles: TNCOutputFiles): TNCCommandResult;
var
  Folder: string;
  Requests: TNCStartRequests;
  OnWait: TNCWaitEvent;
begin
  Folder := '';
  Requests := nil;
  OnWait := nil;
  if ServedKey <> '' then Folder := CreatePrivateFolder('ncrequests');
  // Also without a folder: this program may itself be a command of a NeuralCoder.
  SetCommandVariable(csStartRequestsVariable, Folder);
  try
    if Folder <> '' then
    begin
      Requests := TNCStartRequests.Create(Folder);
      OnWait := @Requests.Serve;
    end;
    Result := RunWithPictures(Commands, TakesPictures, TimeoutSeconds, MaxOutputChars,
      WorkingDirectory, StopCheck, Pictures, OnOutput, OnWait, OutputFiles);
  finally
    Requests.Free;
    SetCommandVariable(csStartRequestsVariable, '');
    if Folder <> '' then DeleteRequestFolder(Folder);
  end;
end;

{ The side of ncmsg }

function RequestText(const Options: TNCStartOptions): string;
var
  Folder: TNCMessageFolder;
begin
  Result := csNameOption + Options.ParentName + #0 +
    csPathOptions[0] + Options.Folder.Path + #0 +
    csPathOptions[1] + Options.WorkingDirectory + #0 +
    csNumberOptions[0] + IntToStr(Options.Count) + #0 +
    csNumberOptions[1] + IntToStr(Options.MaxMembers) + #0;
  for Folder in Options.FurtherFolders do
    Result := Result + csPathOptions[2] + Folder.Path + #0;
end;

function ParseAnswer(Content: string): TNCStartAnswer;
var
  Numbers: TStringArray;
  ByteCount: integer;
begin
  Numbers := Copy2SymbDel(Content, #10).Split([' ']);
  if (Length(Numbers) <> 2) or not TryStrToInt(Numbers[0], Result.ExitCode) or
    not TryStrToInt(Numbers[1], ByteCount) or (ByteCount < 0) then
    exit(ProblemAnswer('the answer of NeuralCoder cannot be read. ncmsg status shows' +
      ' which agents run.'));
  Result.Output := Copy(Content, 1, ByteCount);
  Result.ErrorOutput := Copy(Content, ByteCount + 1, MaxInt);
end;

function RequestStart(const Folder: string; const Options: TNCStartOptions;
  IsInterrupted: TNCInterruptCheck): TNCStartAnswer;
var
  Path, Content, Problem: string;
  Deadline: QWord;
  IsCancelled: boolean;
begin
  Path := PathInFolder(Folder, IntToStr(GetProcessID()));
  // Of an earlier process with this id.
  FpUnlink(Path + csAnswerSuffix);
  FpUnlink(Path + csCancelSuffix);
  try
    SaveNewFile(Path + csRequestSuffix, RequestText(Options));
  except
    on E: Exception do
      exit(ProblemAnswer('NeuralCoder cannot be asked for the start: ' +
        VisibleLine(E.Message) + '. The folder of ' + csStartRequestsVariable +
        ' exists only while its command block runs.' + csNothingDone));
  end;
  IsCancelled := false;
  Deadline := GetTickCount64() + QWord(StartTimeoutSeconds(Options.Count) +
    csExtraWaitSeconds) * 1000;
  repeat
    Sleep(csCheckMilliseconds);
    if ReadRegularFile(Path + csAnswerSuffix, csMaxAnswerBytes, Content,
      Problem) = nfrRead then
    begin
      FpUnlink(Path + csAnswerSuffix);
      FpUnlink(Path + csCancelSuffix);
      exit(ParseAnswer(Content));
    end;
    if not DirectoryExists(Folder) then exit(ProblemAnswer(csBlockEnded));
    if IsCancelled or not IsInterrupted() then continue;
    IsCancelled := true;
    if FpUnlink(Path + csRequestSuffix) = 0 then
    begin
      // NeuralCoder has not seen it.
      Result.Output := '';
      Result.ErrorOutput := 'Interrupted.'#10;
      Result.ExitCode := csExitInterrupted;
      exit;
    end;
    try
      SaveNewFile(Path + csCancelSuffix, '');
    except
      on E: Exception do ; // the folder is gone, as the next round sees
    end;
  until GetTickCount64() >= Deadline;
  FpUnlink(Path + csRequestSuffix);
  Result := ProblemAnswer('NeuralCoder did not answer. ncmsg status shows which agents' +
    ' run.');
end;
{$ELSE}
function RunCommandBlock(const Commands: string; TakesPictures: boolean;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string;
  StopCheck: TNCStopCheck; out Pictures: TNCPictures;
  OnOutput: TNCTextEvent; OutputFiles: TNCOutputFiles): TNCCommandResult;
begin
  SetCommandVariable(csStartRequestsVariable, '');
  Result := RunWithPictures(Commands, TakesPictures, TimeoutSeconds, MaxOutputChars,
    WorkingDirectory, StopCheck, Pictures, OnOutput, nil, OutputFiles);
end;

function RequestStart(const Folder: string; const Options: TNCStartOptions;
  IsInterrupted: TNCInterruptCheck): TNCStartAnswer;
begin
  Result := ProblemAnswer('starting agents needs Linux.');
end;
{$ENDIF}

end.
