local ids = { [7] = true, [23] = true, [28] = true, [50] = true, [91] = true, [123] = true }
addCommandHandler("skinidea", function(player, _, arg)
    local id = tonumber(arg)
    if not id or not ids[id] then
        outputChatBox("Use /skinidea 7, 23, 28, 50, 91 or 123", player, 255, 205, 100)
        return
    end
    if not setElementModel(player, id) then
        outputChatBox("Could not change skin.", player, 255, 80, 80)
    end
end)
