# CAI Neural API: web user interface (beta)

Use AI models in your browser, on your own computer: chat, pictures, video,
speech, music, translation, tables and training of image classifiers.

![The Home screen](docs/home.png)

## Compile and run

You need [Lazarus](https://www.lazarus-ide.org/) with Free Pascal 3.2.2, on
Linux or Windows. From the main folder of this repository:

```bash
lazbuild webui/server/WebUIServer.lpi
bin/x86_64-linux/bin/WebUIServer
```

On Windows, start `bin\x86_64-win64\bin\WebUIServer.exe`.

Then open http://127.0.0.1:8090/ in your browser. Press Ctrl+C in the terminal
to stop the program.

## More

- [Running the server](docs/RUNNING.md): options, folders, ffmpeg, Windows
- [Security](docs/SECURITY.md): there is no login; read this before you use `--host`
- For developers: [architecture](docs/ARCHITECTURE.md), [HTTP API](docs/API.md),
  [browser code](docs/CLIENT.md), [screen design](DESIGN.md), [model list](docs/CATALOGUE.md)

## Licence

The source files state the GNU GPL, version 2 or later; the repository's
[`LICENSE`](../LICENSE) is the GNU LGPL 2.1 with
[an exception](../LICENSE-EXCEPTION.LGPL). Each model has its own licence, shown
before its download.
