-- ID 287 (army): texture replacement only; keep the game's original DFF.
local gangTXD

addEventHandler("onClientResourceStart", resourceRoot, function()
    gangTXD = engineLoadTXD("army_Gang.txd")
    if not gangTXD then
        outputDebugString("Gang ID287: failed to load TXD", 1)
        return
    end
    if not engineImportTXD(gangTXD, 287) then
        outputDebugString("Gang ID287: failed to import TXD", 1)
    end
end)

addEventHandler("onClientResourceStop", resourceRoot, function()
    if gangTXD then
        engineRestoreModel(287)
    end
end)
