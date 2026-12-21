local allowed = { [98] = true, [116] = true, [164] = true, [271] = true }
addCommandHandler("randomlook", function(player, command, number)
    local id = tonumber(number)
    if not id or not allowed[id] then
        outputChatBox("Use /randomlook 98, 116, 164, or 271", player, 255, 210, 100)
        return
    end
    if not setElementModel(player, id) then
        outputChatBox("Could not change your skin.", player, 255, 80, 80)
    end
end)
