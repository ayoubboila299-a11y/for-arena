local ids = {7, 23, 28, 50, 91, 123}
local txds, imported = {}, {}
addEventHandler("onClientResourceStart", resourceRoot, function()
    for _, id in ipairs(ids) do
        local txd = engineLoadTXD("txd/" .. id .. ".txd")
        if txd then
            txds[id] = txd
            if engineImportTXD(txd, id) then
                imported[id] = true
            else
                outputDebugString("random_real_skins: failed to import TXD for " .. id, 1)
                destroyElement(txd)
                txds[id] = nil
            end
        else
            outputDebugString("random_real_skins: failed to load TXD for " .. id, 1)
        end
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    for _, id in ipairs(ids) do
        if imported[id] then engineRestoreModel(id) end
        if isElement(txds[id]) then destroyElement(txds[id]) end
    end
end)
