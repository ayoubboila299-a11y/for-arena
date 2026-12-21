-- Optional test command; available to all players. Remove from meta.xml if unwanted.
addCommandHandler("suit171", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 171) then
        outputChatBox("Suit selected (ID 171).", player, 210, 220, 235)
    end
end)
