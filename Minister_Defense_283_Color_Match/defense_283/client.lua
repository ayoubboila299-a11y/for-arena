local txd, imported
addEventHandler("onClientResourceStart", resourceRoot, function()
    txd = engineLoadTXD("csher.txd")
    if not txd then
        outputDebugString("defense_283: failed to load csher.txd", 1)
        return
    end
    imported = engineImportTXD(txd, 283)
    if not imported then
        outputDebugString("defense_283: failed to import TXD for ID 283", 1)
        destroyElement(txd)
        txd = nil
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    if imported then engineRestoreModel(283) end
    if isElement(txd) then destroyElement(txd) end
end)
