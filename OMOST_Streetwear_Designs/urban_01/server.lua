-- Set the player using /urban1 to skin ID 7.
addCommandHandler("urban1", function(player)
    if isElement(player) and getElementType(player) == "player" then
        setElementModel(player, 7)
    end
end)
