// Fallback for platforms without a native chooser wired up (Linux, Windows).
// The GUI hides its Browse buttons when fileDialogAvailable() is false.

#include "utilities/file_dialog.h"

namespace file_dialog
{

bool fileDialogAvailable() { return false; }

bool pickPath(PickMode, const std::string&, const std::string&, std::string&) { return false; }

} // namespace file_dialog
