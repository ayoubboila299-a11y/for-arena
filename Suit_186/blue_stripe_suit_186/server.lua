-- Test command is available to all players. Remove this script from meta.xml if unwanted.
addCommandHandler("suit186", function(player)
    if not isElement(player) or getElementType(player) ~= "player" then return end
    if setElementModel(player, 186) then
        outputChatBox("Blue stripe suit selected (ID 186).", player, 180, 210, 250)
    end
end)
