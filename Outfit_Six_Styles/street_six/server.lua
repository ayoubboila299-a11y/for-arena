-- Optional public test commands: /look115, /look102, /look180, /look177, /look176, /look305.
-- Remove this script from meta.xml if public model selection is unwanted.
for _, id in ipairs({115, 102, 180, 177, 176, 305}) do
    local modelID = id
    addCommandHandler("look" .. modelID, function(player)
        if not isElement(player) or getElementType(player) ~= "player" then return end
        if setElementModel(player, modelID) then
            outputChatBox("Selected model ID " .. modelID, player, 210, 220, 235)
        end
    end)
end
