-- Set the player using /urban2 to skin ID 7.
addCommandHandler("urban2", function(player)
    if isElement(player) and getElementType(player) == "player" then
        setElementModel(player, 7)
    end
end)
