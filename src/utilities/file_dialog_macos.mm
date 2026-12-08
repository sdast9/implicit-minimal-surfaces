// macOS implementation of utilities/file_dialog.h using NSOpenPanel.
// Compiled as Objective-C++ (see src/CMakeLists.txt); no ARC.

#include "utilities/file_dialog.h"

#import <AppKit/AppKit.h>

#include <filesystem>
#include <system_error>

namespace file_dialog
{

bool fileDialogAvailable() { return true; }

bool pickPath(PickMode mode, const std::string& title, const std::string& startPath, std::string& outPath)
{
    bool picked = false;
    @autoreleasepool
    {
        // GLFW's window; restore its key status afterwards so keyboard input
        // goes back to the viewer once the panel closes.
        NSWindow* previousKey = [NSApp keyWindow];

        NSOpenPanel* panel = [NSOpenPanel openPanel];
        [panel setAllowsMultipleSelection:NO];
        [panel setResolvesAliases:YES];
        [panel setCanChooseFiles:(mode != PickMode::Directory)];
        [panel setCanChooseDirectories:(mode != PickMode::File)];
        [panel setCanCreateDirectories:(mode != PickMode::File)];
        if (!title.empty())
        {
            NSString* t = [NSString stringWithUTF8String:title.c_str()];
            if (t != nil)
            {
                [panel setMessage:t];
                [panel setTitle:t];
            }
        }

        if (!startPath.empty())
        {
            std::error_code ec;
            std::filesystem::path p = std::filesystem::absolute(std::filesystem::path(startPath), ec);
            if (!ec)
            {
                if (!std::filesystem::is_directory(p, ec)) p = p.parent_path();
                if (!p.empty() && std::filesystem::is_directory(p, ec))
                {
                    NSString* dir = [NSString stringWithUTF8String:p.string().c_str()];
                    if (dir != nil) [panel setDirectoryURL:[NSURL fileURLWithPath:dir isDirectory:YES]];
                }
            }
        }

        if ([panel runModal] == NSModalResponseOK)
        {
            NSURL* url = [[panel URLs] firstObject];
            const char* s = (url != nil) ? [[url path] fileSystemRepresentation] : nullptr;
            if (s != nullptr && s[0] != '\0')
            {
                outPath = s;
                picked = true;
            }
        }

        if (previousKey != nil) [previousKey makeKeyAndOrderFront:nil];
    }
    return picked;
}

} // namespace file_dialog
