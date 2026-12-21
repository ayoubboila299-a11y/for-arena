-- Optional test command; accessible to all players. Remove from meta.xml if unwanted.
addCommandHandler("outfit104", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 104) then
        outputChatBox("White outfit selected (ID 104).", player, 210, 220, 235)
    end
end)
