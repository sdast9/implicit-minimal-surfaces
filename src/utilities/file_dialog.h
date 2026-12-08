#pragma once

// Native file / directory chooser used by the GUI's "Browse..." buttons.
//
// macOS: NSOpenPanel (file_dialog_macos.mm).
// Other platforms: no native chooser is wired up yet; fileDialogAvailable()
// returns false and the GUI hides the Browse buttons (the text fields still work).

#include <string>

namespace file_dialog
{

enum class PickMode
{
    File,          // an existing file
    Directory,     // an existing directory (the panel can create a new one)
    FileOrDirectory,
};

// True if a native chooser is available on this platform.
bool fileDialogAvailable();

// Shows a modal chooser. `startPath` (may be empty) seeds the initial location:
// if it names an existing directory the panel opens there, otherwise in its parent.
// Returns true and fills `outPath` when the user picks something; returns false
// (leaving `outPath` untouched) on cancel or if no chooser is available.
bool pickPath(PickMode mode, const std::string& title, const std::string& startPath, std::string& outPath);

} // namespace file_dialog
