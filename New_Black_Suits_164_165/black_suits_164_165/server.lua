local function selectSkin(player, id)
    if not setElementModel(player, id) then
        outputChatBox("Could not select skin " .. id, player, 255, 80, 80)
    end
end
addCommandHandler("blacksuit164", function(player) selectSkin(player, 164) end)
addCommandHandler("blacksuit165", function(player) selectSkin(player, 165) end)
