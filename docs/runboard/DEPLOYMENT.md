# RunBoard deployment and recovery

The application is registered with the platform `appctl`; it does not require
an autostart entry. Qtopia remains the default after board startup. The target
binary and host RB1 encoder must be deployed as a matching pair: an older
target does not render the compact per-GPU fields.

Before changing the installed target, stop RunBoard through the existing
lifecycle, confirm `APPSTOP` and Qtopia, and record the installed binary's
size and checksum. Preserve a verified backup before replacement. Upload the
new binary to `/tmp`, compare its checksum with the local build, install it to
the registered application path and verify the installed checksum and mode.
Do not overwrite the Codex Monitor application or change boot scripts.

After installation, check the app list and status, start RunBoard through
Control, verify real GPU data, then stop it and verify Qtopia. Reboot validation
must confirm the installed checksum and normal Qtopia/appctl baseline after
startup; visual LCD confirmation remains an on-site check.

For recovery, stop the application through `appctl`, verify Qtopia, restore
the previously verified binary and mode, and verify its checksum before
restarting. A temporary bind mount is removed with `umount`; the underlying
binary remains unchanged. The deployment helper defaults to plan-only mode.
