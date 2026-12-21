-- Optional test command accessible to all players; remove it from meta.xml if not wanted.
addCommandHandler("outfit59", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 59) then
        outputChatBox("Navy and white outfit selected (ID 59).", player, 210, 220, 235)
    end
end)
