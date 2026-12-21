-- Optional test command; available to all players. Remove from meta.xml if unwanted.
addCommandHandler("suit164", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 164) then
        outputChatBox("Suit selected (ID 164).", player, 210, 220, 235)
    end
end)
