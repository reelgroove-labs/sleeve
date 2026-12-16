# Publish a Sleeve update

1. Update both version fields in `build.sh`. Increment the integer build number
   even when the display version changes. Update the changelog and README download.
2. Build with `zsh build.sh` and run `zsh scripts/check.sh`.
3. On the release Mac, use a Keychain that has a valid Apple **Developer ID
   Application** identity and its private key. Set `SLEEVE_DEVELOPER_ID` to the
   identity's full name and `SLEEVE_NOTARY_PROFILE` to the name of the saved
   `notarytool` Keychain profile. Run
   `zsh scripts/prepare-notarized-update.sh Sleeve.app <output-directory>`.
   This signs a temporary copy, submits it to Apple's notary service, staples
   the ticket, and checks Gatekeeper before creating the setup ZIP, app-only ZIP
   and candidate `appcast.xml`. Keep the existing Sparkle key in Keychain under
   account `sleeve`.
4. Test a first launch from the setup ZIP and a Sparkle upgrade from the current
   public version. Test the app that was installed by the upgrade.
5. Push the release commit and publish a GitHub release at `v<version>` with
   both ZIPs. Confirm that GitHub serves the exact signed app-only ZIP.
6. Copy the candidate appcast to the repository root, commit it and push it to
   `main`. Publish the feed only after its archive is downloadable.

`scripts/prepare-update.sh` can still produce local test archives from a build
signed with the local Sleeve Signing identity. Those builds do not carry an
Apple notarization ticket.
