# World-space autofocus

Resolve the optional `remixapi_SubmitDofFocus` export from D3D9 after initialization.
`public/include/remix/remix_dof_focus.h` defines its function pointer type and flags.
A successful bridge return acknowledges admission of the command. On first use,
the bridge verifies server and registered runtime support. Later commands travel
asynchronously in D3D9 draw order.

- Use `REMIXAPI_DOF_FOCUS_TARGET` with a finite focal point in game world space.
- Add `REMIXAPI_DOF_FOCUS_CUT` to reset the focus history on a shot cut.
- Send zero flags and coordinates to clear the target. The cut flag can also be
  sent alone to reset the screen-focus history.

Submit the point for each rendered frame before the first draw that can trigger
RTX presentation. In games with early injection that means before HUD drawing.
The runtime uses the latest target in that frame and scene epoch. It rejects targets
projected behind or outside the camera and uses its own camera to measure depth.
Choose a visible point in the host to avoid pulling focus through an obstruction.

The normal autofocus settings still control smoothing and focus offset. Screen
autofocus resumes in frames without a valid target. The export does not change the
user's DOF or autofocus switches.
