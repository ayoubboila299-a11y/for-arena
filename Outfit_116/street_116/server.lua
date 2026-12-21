-- Optional test command; available to all players. Remove from meta.xml if unwanted.
addCommandHandler("street116", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 116) then
        outputChatBox("Street outfit selected (ID 116).", player, 210, 220, 235)
    end
end)
