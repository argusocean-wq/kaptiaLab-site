# Local AI Agent Windows Installer — Release Notes

## Release type
Maintenance rebuild. The desktop application runtime is unchanged in this release; no new inference backend or modality is claimed.

## Versioning
- Installer release labels now use the `vM.mm` format derived from the installer workflow build number.
- The website normalizes legacy build-number release labels for display while preserving the original release tag as the download source.

## Website changes included in this release announcement
- The homepage “Explore the multimodal ecosystem” action now opens a dedicated supported-model catalog page.
- The catalog documents the currently integrated Transformers text-generation path, model source options, accepted weight/tokenizer artifacts, and quantization choices.
- Compatibility caveats are explicit: accepting a model repository or artifact format does not guarantee that every model architecture will run on every device.
- The website release announcement now displays the detailed release notes supplied with each installer release, instead of only a generic build message.

## Installer and validation
- Windows Setup is rebuilt from the current application source snapshot.
- Existing Windows CI gates remain required: compilation, regression tests, embedded application archive checks, PE validation, SHA-256 generation, and frozen-installer import smoke test.
- This maintenance rebuild does not add image generation, audio, video, or other multimodal inference backends to the desktop runtime.

## Scope
The supported-model catalog is a website information page. It does not automatically download models, change model defaults, or claim that unintegrated inference backends are available.


## Windows GitHub CLI companion

- Local AI Agent Setup now detects an existing GitHub CLI installation and skips duplicate downloads.
- If GitHub CLI is missing and WinGet is available, Setup installs the official `GitHub.cli` package and verifies it with `gh --version`.
- This is an optional companion: missing WinGet or a failed CLI installation does not block Local AI Agent.
- Setup does not sign in to GitHub or create credentials. The built-in REST integration and Local AI Agent application updater remain independent of the CLI.
