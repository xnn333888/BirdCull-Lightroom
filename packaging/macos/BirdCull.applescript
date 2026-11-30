on run
    set dataPath to POSIX path of (path to application support folder from user domain)
    try
        do shell script quoted form of (dataPath & "BirdCull/OpenBirdCull")
    on error messageText
        display alert "BirdCull 无法启动" message messageText as critical
    end try
end run
