-- Optional test command; available to all players. Remove from meta.xml if unwanted.
addCommandHandler("coat249", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 249) then
        outputChatBox("Coat selected (ID 249).", player, 210, 220, 235)
    end
end)
