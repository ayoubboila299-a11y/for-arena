-- Optional test command available to all players; remove from meta.xml if unwanted.
addCommandHandler("outfit271", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 271) then
        outputChatBox("Streetwear skin selected (ID 271).", player, 210, 220, 235)
    end
end)
