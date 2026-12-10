# Publish a Sleeve update

1. Update both version fields in `build.sh`. Increment the integer build number
   even when the display version changes. Update the changelog and README download.
2. Build with `zsh build.sh` and run `zsh scripts/check.sh`.
3. Run `zsh scripts/prepare-update.sh <output-directory>` on the release Mac.
   This produces the setup ZIP, an app-only ZIP and a candidate `appcast.xml`.
   The Sparkle private key is in Keychain under account `sleeve`.
4. Push the release commit and publish a GitHub release at `v<version>` with
   both ZIPs. Confirm that GitHub serves the exact signed app-only ZIP.
5. Copy the candidate appcast to the repository root, commit it and push it to
   `main`. Publish the feed only after its archive is downloadable.

The fixed Sleeve Signing identity keeps the app's local signing identity stable
across updates. Verify the app signature and the signed archive before publishing.
