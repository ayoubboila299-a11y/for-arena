local ids = {164, 165}
local loaded, imported = {}, {}
addEventHandler("onClientResourceStart", resourceRoot, function()
    for _, id in ipairs(ids) do
        local txd = engineLoadTXD("txd/" .. id .. ".txd")
        if not txd then
            outputDebugString("black_suits_164_165: failed to load TXD " .. id, 1)
        else
            loaded[id] = txd
            if engineImportTXD(txd, id) then
                imported[id] = true
            else
                outputDebugString("black_suits_164_165: import failed for " .. id, 1)
                destroyElement(txd)
                loaded[id] = nil
            end
        end
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    for _, id in ipairs(ids) do
        if imported[id] then engineRestoreModel(id) end
        if isElement(loaded[id]) then destroyElement(loaded[id]) end
    end
end)
