-- Demo command available to all players; remove from meta.xml if unwanted.
addCommandHandler("casual124", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 124) then
        outputChatBox("Casual star skin selected (ID 124).", player, 190, 210, 230)
    end
end)
