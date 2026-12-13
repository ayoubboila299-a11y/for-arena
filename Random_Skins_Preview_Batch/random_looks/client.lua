local ids = {98, 116, 164, 271}
local loaded, imported = {}, {}
addEventHandler("onClientResourceStart", resourceRoot, function()
    for _, id in ipairs(ids) do
        local txd = engineLoadTXD("txd/" .. id .. ".txd")
        if txd then
            loaded[id] = txd
            if engineImportTXD(txd, id) then
                imported[id] = true
            else
                outputDebugString("random_looks: import failed for " .. id, 1)
                destroyElement(txd)
                loaded[id] = nil
            end
        else
            outputDebugString("random_looks: TXD load failed for " .. id, 1)
        end
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    for _, id in ipairs(ids) do
        if imported[id] then engineRestoreModel(id) end
        if isElement(loaded[id]) then destroyElement(loaded[id]) end
    end
end)
