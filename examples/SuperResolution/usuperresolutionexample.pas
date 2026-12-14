unit usuperresolutionexample;

{$mode objfpc}{$H+}

interface
uses
  neuralnetwork, Classes, SysUtils;

const
  csExampleBaseFileName: string = 'super-resolution-7-64-sep';
  csExampleFileName: string = csCAISuperResolutionFileName;
  // Where the trained file lives in the repository (bundled with the web UI).
  csExampleBundledFolder = 'webui/catalogue/upscale/';

function CreateResizingNN(SizeX, SizeY: integer; FileName: string): THistoricalNets;
procedure LoadResizingWeights(NN: TNNet; FileName: string; FailIfNotFound: boolean = false);

implementation

function CreateResizingNN(SizeX, SizeY: integer; FileName: string): THistoricalNets;
var
  NN: THistoricalNets;
begin
  NN := THistoricalNets.Create();
  NN.AddCAISuperResolution(SizeX, SizeY);
  LoadResizingWeights(NN, FileName, true);
  Result := NN;
end;

procedure LoadResizingWeights(NN: TNNet; FileName: string; FailIfNotFound: boolean = false);
const
  // From examples/SuperResolution, then from bin/<cpu>-<os>/bin.
  csRepositoryRoots: array[0..1] of string = ('../../', '../../../');
var
  RootPos: integer;
  Folder: string;
begin
  if FileExists(FileName) then
  begin
    NN.LoadDataFromFile(FileName);
    WriteLn('Neural network file found:', FileName);
    exit;
  end;
  for RootPos := 0 to High(csRepositoryRoots) do
  begin
    Folder := csRepositoryRoots[RootPos] + csExampleBundledFolder;
    if FileExists(Folder + FileName) then
    begin
      NN.LoadDataFromFile(Folder + FileName);
      WriteLn('Neural network file found at ', Folder, ' : ', FileName);
      exit;
    end;
  end;
  if FailIfNotFound then
  begin
    WriteLn('ERROR: '+FileName+' can''t be found. Please run SuperResolutionTrain.');
    ReadLn;
  end;
end;

end.
