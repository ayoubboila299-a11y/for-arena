-- Optional test command available to all players; remove it from meta.xml if unwanted.
addCommandHandler("outfit154", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 154) then
        outputChatBox("Black streetwear selected (ID 154).", player, 210, 220, 235)
    end
end)
